"""模型服务客户端：生成、VLM、Embedding、Rerank，统一走 OpenAI 兼容网关。

- Worker（同步）用 ``OpenAI``，并发用线程池；API（异步）用 ``AsyncOpenAI`` 做流式生成。
- 开启 Langfuse 时，API 的异步客户端换成 Langfuse 封装版，调用自动进入问答链路追踪。
- 测试里整体替换本模块的函数，不发真实请求。
"""

import base64
from functools import lru_cache

import httpx
from openai import AsyncOpenAI, OpenAI

from app.core.config import get_settings
from app.services import tracing


class ModelNotConfigured(RuntimeError):
    pass


def _api_key() -> str:
    key = get_settings().llm_api_key
    if not key:
        raise ModelNotConfigured("未配置模型 API Key（环境变量 LLM_API_KEY）")
    return key


@lru_cache
def sync_client() -> OpenAI:
    s = get_settings()
    return OpenAI(base_url=s.llm_base_url, api_key=_api_key(), timeout=s.llm_timeout, max_retries=2)


@lru_cache
def async_client() -> AsyncOpenAI:
    s = get_settings()
    cls = tracing.openai_module().AsyncOpenAI if tracing.enabled() else AsyncOpenAI
    return cls(base_url=s.llm_base_url, api_key=_api_key(), timeout=s.llm_timeout, max_retries=2)


def embed(texts: list[str], task: str = "retrieval.passage") -> list[list[float]]:
    """批量向量化。jina-embeddings-v3 区分 passage / query 两种任务，网关不认识的参数会被忽略。"""
    s = get_settings()
    resp = sync_client().embeddings.create(
        model=s.embedding_model, input=texts, extra_body={"task": task, "dimensions": s.embedding_dim}
    )
    return [d.embedding for d in sorted(resp.data, key=lambda d: d.index)]


async def aembed_query(text: str) -> list[float]:
    s = get_settings()
    resp = await async_client().embeddings.create(
        model=s.embedding_model,
        input=[text],
        extra_body={"task": "retrieval.query", "dimensions": s.embedding_dim},
    )
    return resp.data[0].embedding


async def arerank(
    query: str, documents: list[str], top_n: int, model: str | None = None
) -> list[tuple[int, float]]:
    """调用 /rerank，返回 [(原始下标, 分数)]，按分数降序。gte-rerank-v2 必须传 top_n。"""
    s = get_settings()
    async with httpx.AsyncClient(timeout=s.llm_timeout) as client:
        resp = await client.post(
            f"{s.llm_base_url.rstrip('/')}/rerank",
            headers={"Authorization": f"Bearer {_api_key()}"},
            json={"model": model or s.rerank_model, "query": query, "documents": documents, "top_n": top_n},
        )
        resp.raise_for_status()
    results = resp.json().get("results", [])
    return sorted(((r["index"], float(r["relevance_score"])) for r in results), key=lambda x: -x[1])


CAPTION_PROMPT = """你是金融文档的图片转写员。任务是把图片里能看到的信息如实转写成文字，供检索和问答使用。
要求：
1. 只写图片上看得到的内容：不推测、不估算、不补充图外知识；看不清的数字写"?"。
2. 图表（柱状 / 折线 / 饼图等）：
   - 第一行写：图表标题、图表类型、单位、时间范围；
   - 写出坐标轴含义和图例中的全部系列名称；
   - 逐个系列、逐个类别（年份 / 季度 / 分类）列出图上标注的数值，用 Markdown 表格，行是类别、列是系列；
     图上没标数值的，只写能从刻度直接读出的大致值并加"约"，读不出就写"?"；
   - 最后用一两句话写图上明显的趋势或最高 / 最低点。
3. 表格：完整转写为 Markdown 表格，保留表头、合并单元格的含义（在每个单元格重复写出）和单位，不省略行。
4. 流程图、组织架构图：按层级列出节点和连接关系。
5. 截图、照片：概括内容并转写其中的文字。
如果图片只是 logo、图标、装饰或没有可用信息，只回复：无信息"""
NO_INFO = "无信息"
CAPTION_VERSION = 3  # 改提示词或调用参数时加一，让旧的图片描述缓存失效（v3：转写式提示词 + 区域截图）


def caption_image(image: bytes, mime: str = "image/png", context: str | None = None) -> str:
    """调用 VLM 生成图片描述；判定为装饰图时返回空字符串。"""
    data_url = f"data:{mime};base64,{base64.b64encode(image).decode()}"
    prompt = CAPTION_PROMPT + (
        f"\n\n图片所在位置和标题（仅供理解，不要当作图上内容转写）：{context}" if context else ""
    )
    resp = sync_client().chat.completions.create(
        model=get_settings().vlm_model,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": data_url}},
                    {"type": "text", "text": prompt},
                ],
            }
        ],
        max_tokens=2500,
        temperature=0.1,
        extra_body=get_settings().vlm_extra_body or None,
    )
    text = (resp.choices[0].message.content or "").strip()
    return "" if text.startswith(NO_INFO) or len(text) < 8 else text


CONTEXT_PROMPT = """你在为一份文档建立检索索引。下面是《{title}》中的一段内容{heading}。
请用 1–2 句话说明这段内容讲的是什么，让它脱离原文也能被检索到：
- 写明主体（公司 / 机构）、时间或报告期，以及涉及的科目、指标、表格或图表名称；
- 如果有表格，说明表格统计的对象、维度（如按类别、按地区、按年份）和合计项的名称；
- 只陈述内容里有的信息，不要写具体数值，不要推测和评价；
- 用与原文相同的语言回答，中文不超过 100 字，英文不超过 60 词，直接输出这段说明。

<content>
{content}
</content>"""
CONTEXT_VERSION = 1  # 改提示词时加一，让旧的上下文缓存失效


def contextualize(title: str, heading: str, content: str) -> str:
    """给一个父块写检索用的上下文说明（Contextual Retrieval）。"""
    s = get_settings()
    prompt = CONTEXT_PROMPT.format(
        title=title or "未命名文档",
        heading=f"（章节：{heading}）" if heading else "",
        content=content[:4000],
    )
    resp = sync_client().chat.completions.create(
        model=s.chunk_context_model or s.chat_model,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=300,
        temperature=0.1,
        extra_body=s.chat_extra_body or None,
    )
    return " ".join((resp.choices[0].message.content or "").split())[:400]


REREAD_PROMPT = """请根据问题读取这张图（图表 / 表格 / 截图），只写和问题有关、图上看得到的信息：
- 列出问题涉及的系列、类别和对应数值，标明单位；注意按图例颜色区分系列，不要张冠李戴；
- 图上没标数值时写"约"并说明是按刻度估读，读不出就写"图中无法读出"；
- 不推测、不补充图外知识，不要直接回答问题。
问题：{question}
入库时的图片描述（可能不完整或有误，以图为准）：{caption}"""


async def areread_image(image: bytes, mime: str, question: str, caption: str = "") -> str:
    """问答时针对问题重新读图（"look at images twice"）。"""
    data_url = f"data:{mime};base64,{base64.b64encode(image).decode()}"
    resp = await async_client().chat.completions.create(
        model=get_settings().vlm_model,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": data_url}},
                    {
                        "type": "text",
                        "text": REREAD_PROMPT.format(question=question, caption=caption[:1500] or "无"),
                    },
                ],
            }
        ],
        max_tokens=800,
        temperature=0.1,
        extra_body=get_settings().vlm_extra_body or None,
    )
    return (resp.choices[0].message.content or "").strip()
