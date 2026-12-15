"""自适应 RAG 问答图（LangGraph）。

    START ─► rewrite ─► retrieve ─► grade ─┬─► generate ─► END
                           ▲               │
                           └─── refine ◄───┘  精排最高分低于阈值，且还有补检轮次

- rewrite：多轮对话时把最新问题改写成可独立检索的问题；单轮直接跳过，不花模型调用。
- retrieve：混合召回 → 精排 → 父块回填。refine 之后用"原问题 + 子查询"多路召回，仍以原问题精排。
- grade：不调模型，只看精排最高分。大多数问题一轮就够，额外开销只花在检索没把握的问题上。
- refine：让模型把问题改写或拆分成 1–3 个检索查询（补全主体和年份、换成报表术语、拆开对比项）。
- generate：拼上下文、流式生成。

节点通过 LangGraph 的 custom stream 推送 progress / citations / delta 事件，由 chat.answer_stream 转成 SSE。
只检索不生成（/search 接口、离线评测）时用不带 generate 的同一张图，保证评测的就是线上链路。
"""

import asyncio
import json
import re
import time
from functools import lru_cache
from typing import Literal, TypedDict

from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from loguru import logger

from app.core.config import get_settings
from app.db.session import get_async_sessionmaker
from app.services import llm, storage, tracing
from app.services.retrieval import Hit, build_context, retrieve

SYSTEM_PROMPT = """你是金融文档问答助手。请只根据"参考资料"回答用户问题：
- 引用资料时在句末用 [编号] 标注来源，例如：营业收入为 3,375 亿元[1]。
- 数字、日期、单位必须与资料一致，不要自行推算资料中没有的数据；需要计算时写出计算过程。
- 问题里的名称与资料里的科目、指标叫法不完全一致时（如问"工程原材料"，表中是"原材料"），用最接近的项目作答，
  并注明对应关系；不要因为叫法不同就说找不到。
- 先给出结论（是 / 否、数值），再给依据。
- 只有资料里确实没有相关数据时，才说明"资料中没有找到相关信息"，不要编造。
- 用与问题相同的语言作答（英文问题用英文回答），简洁、有条理。"""

REWRITE_PROMPT = """根据对话历史，把用户的最新问题改写成一个可以独立检索的完整问题（补全指代和省略），只输出改写后的问题。

对话历史：
{history}

最新问题：{question}"""

REFINE_PROMPT = """用下面的问题在金融文档库里检索，结果相关度不高。请给出 1–3 个更容易命中原文的检索查询：
- 问题涉及多个对象、年份或指标（对比、变化、合计）时，拆成每个对象 / 指标各一个查询；
- 补全公司名、报告期等主体信息，使用财报里的规范说法（如"归属于母公司股东的净利润""营业收入"）；
- 查询用与文档相同的语言，简短，像原文里会出现的句子或表格标题。
只输出 JSON：{{"queries": ["...", "..."]}}

问题：{question}
目前检索到的片段（可能不相关）：
{seen}"""


def answer_language_hint(question: str) -> str:
    """系统提示词是中文，模型容易一律用中文回答；英文问题在用户消息末尾再明确要求一次（放在最后，最不容易被忽略）。"""
    letters = sum(c.isascii() and c.isalpha() for c in question)
    cjk = sum("\u4e00" <= c <= "\u9fff" for c in question)
    return "\n\nAnswer in English." if letters > 0 and cjk == 0 else ""


class RAGState(TypedDict, total=False):
    kb_id: int
    question: str
    history: list[dict]
    options: dict
    started_at: float
    query: str
    extra_queries: list[str]
    hits: list[Hit]
    score_reliable: bool
    rounds: list[dict]
    stats: dict
    answer: str
    citations: list[dict]


def _emit(event: str, data: dict) -> None:
    get_stream_writer()((event, data))


def format_sources(hits: list[Hit], notes: bool = False) -> str:
    parts = []
    for i, h in enumerate(hits, start=1):
        pages = ""
        if h.page_start:
            pages = (
                f" 第{h.page_start}页" if h.page_start == h.page_end else f" 第{h.page_start}-{h.page_end}页"
            )
        heading = f" · {h.heading}" if h.heading else ""
        summary = f"（说明：{h.summary}）\n" if notes and h.summary else ""
        parts.append(f"[{i}] 《{h.filename}》{pages}{heading}\n{summary}{h.context}")
    return "\n\n".join(parts)


def citation_payload(hits: list[Hit]) -> list[dict]:
    return [{"index": i, **h.to_dict()} for i, h in enumerate(hits, start=1)]


async def _complete(prompt: str, max_tokens: int) -> str:
    resp = await llm.async_client().chat.completions.create(
        model=get_settings().chat_model,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=max_tokens,
        temperature=0,
        extra_body=get_settings().chat_extra_body or None,
    )
    return (resp.choices[0].message.content or "").strip()


async def _reread_images(question: str, all_hits: list[Hit], chosen: list[Hit], stats: dict) -> None:
    """精排结果里的图表切块：带原图和问题让 VLM 定向再读一遍，结果追加到对应上下文后面。

    只看进入上下文的父块里的图片（按精排名次取前几张），并行调用、单张超时或失败就跳过。
    """
    settings = get_settings()
    keys = {h.parent_id or h.chunk_id: h for h in chosen}
    targets: list[tuple[Hit, Hit, bytes]] = []
    seen: set[str] = set()
    for h in all_hits:
        if h.source_type != "image" or not h.image_sha256 or h.image_sha256 in seen:
            continue
        owner = keys.get(h.parent_id or h.chunk_id)
        path = storage.image_path(h.image_sha256)
        if owner is None or not path.exists():
            continue
        seen.add(h.image_sha256)
        targets.append((h, owner, path.read_bytes()))
        if len(targets) >= settings.answer_vision_max_images:
            break
    if not targets:
        return
    _emit("progress", {"step": "vision", "message": f"正在针对问题重新读取 {len(targets)} 张图表"})
    t0 = time.perf_counter()

    async def read(hit: Hit, data: bytes) -> str:
        try:
            return await asyncio.wait_for(
                llm.areread_image(data, storage.image_mime(data), question, hit.content),
                settings.answer_vision_timeout,
            )
        except Exception as exc:  # noqa: BLE001 - 读图失败就用入库时的描述
            logger.warning(f"问答时读图失败 {hit.image_sha256[:12]}: {exc}")
            return ""

    results = await asyncio.gather(*(read(h, data) for h, _, data in targets))
    used = 0
    for (hit, owner, _), text in zip(targets, results, strict=True):
        if text:
            owner.context = f"{owner.context}\n\n【针对本问题重新读图（第{hit.page_start}页）】\n{text}"
            used += 1
    stats["vision_reread"] = used
    stats["vision_ms"] = round((time.perf_counter() - t0) * 1000)


# —— 节点 ——


@tracing.observe("rewrite", as_type="span")
async def rewrite(state: RAGState) -> dict:
    question, history = state["question"], state.get("history") or []
    if not history:
        return {"query": question}
    _emit("progress", {"step": "rewrite", "message": "结合上下文理解问题"})
    text = "\n".join(f"{'用户' if m['role'] == 'user' else '助手'}：{m['content'][:500]}" for m in history)
    try:
        query = await _complete(REWRITE_PROMPT.format(history=text, question=question), 200) or question
    except Exception as exc:  # noqa: BLE001 - 改写失败不影响问答
        logger.warning(f"问题改写失败，使用原问题: {exc}")
        query = question
    stats = dict(state.get("stats") or {})
    if query != question:
        stats["rewritten_query"] = query
    return {"query": query, "stats": stats}


@tracing.observe("retrieve", as_type="retriever")
async def retrieve_node(state: RAGState) -> dict:
    opts, query = state.get("options") or {}, state["query"]
    extra = state.get("extra_queries") or []
    _emit(
        "progress",
        {"step": "retrieve", "message": f"补充检索：{'；'.join(extra)}" if extra else "检索相关资料"},
    )
    rerank = opts.get("rerank", True)
    async with get_async_sessionmaker()() as db:
        hits, rstats = await retrieve(
            db,
            state["kb_id"],
            query,
            opts.get("top_n"),
            mode=opts.get("mode", "hybrid"),
            rerank=rerank,
            extra_queries=extra,
            candidates=opts.get("candidates"),
            rerank_model=opts.get("rerank_model"),
            dedupe=opts.get("dedupe"),
        )
    rounds = [
        *(state.get("rounds") or []),
        {
            "queries": [query, *extra],
            "candidates": rstats.get("candidates", 0),
            "top_score": hits[0].score if hits else None,
            "retrieve_ms": rstats.get("retrieve_ms", 0),
            "rerank_ms": rstats.get("rerank_ms", 0),
        },
    ]
    stats = {**(state.get("stats") or {}), **rstats}
    stats["retrieve_ms"] = sum(r["retrieve_ms"] for r in rounds)
    stats["rerank_ms"] = sum(r["rerank_ms"] for r in rounds)
    stats["rounds"] = rounds
    return {
        "hits": hits,
        "rounds": rounds,
        "stats": stats,
        "score_reliable": rerank and "rerank_error" not in rstats,
    }


def grade(state: RAGState) -> Literal["refine", "done"]:
    """决定是否补检：只在开启自适应、还有轮次、精排分可信且最高分低于阈值时补检。"""
    settings = get_settings()
    agentic = (state.get("options") or {}).get("agentic")
    if agentic is None:
        agentic = settings.agentic_retrieval
    rounds = state.get("rounds") or []
    if not agentic or len(rounds) > settings.agentic_max_rounds:
        return "done"
    if not rounds[-1]["candidates"] or not state.get("score_reliable"):
        return "done"  # 知识库为空，或没有精排分（关闭 rerank / rerank 失败）时无从判断
    hits = state.get("hits") or []
    return "refine" if not hits or hits[0].score < settings.agentic_min_score else "done"


@tracing.observe("refine", as_type="span")
async def refine(state: RAGState) -> dict:
    _emit("progress", {"step": "refine", "message": "检索结果相关度偏低，改写问题后补充检索"})
    seen = "\n".join(
        f"- 《{h.filename}》{h.heading or ''}：{h.content[:80]}" for h in (state.get("hits") or [])[:5]
    )
    stats = dict(state.get("stats") or {})
    try:
        text = await _complete(REFINE_PROMPT.format(question=state["query"], seen=seen or "（无）"), 300)
        match = re.search(r"\{.*\}", text, re.S)
        queries = json.loads(match.group(0)).get("queries", []) if match else []
    except Exception as exc:  # noqa: BLE001 - 补检失败就用已有结果回答
        logger.warning(f"问题拆分失败，使用已有检索结果: {exc}")
        stats["refine_error"] = str(exc)[:200]
        queries = []
    cleaned: list[str] = []
    for q in queries:
        q = str(q).strip()
        if q and q != state["query"] and q not in cleaned:
            cleaned.append(q)
    return {"extra_queries": cleaned[:3], "stats": stats}


def after_refine(state: RAGState) -> Literal["retrieve", "done"]:
    return "retrieve" if state.get("extra_queries") else "done"


@tracing.observe("generate", as_type="chain")
async def generate(state: RAGState) -> dict:
    settings = get_settings()
    all_hits = state.get("hits") or []
    hits = build_context(all_hits, settings.max_context_chars)
    stats = dict(state.get("stats") or {})
    if settings.answer_vision_reread:
        await _reread_images(state["question"], all_hits, hits, stats)
    citations = citation_payload(hits)
    _emit("citations", {"citations": citations, "query": state["query"]})

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages += [{"role": m["role"], "content": m["content"]} for m in state.get("history") or []]
    notes = (state.get("options") or {}).get("context_notes")
    notes = settings.answer_context_notes if notes is None else notes
    sources = format_sources(hits, notes) if hits else "（没有检索到相关资料）"
    question = state["question"]
    messages.append(
        {
            "role": "user",
            "content": f"参考资料：\n{sources}\n\n问题：{question}{answer_language_hint(question)}",
        }
    )

    started = state.get("started_at") or time.perf_counter()
    t_gen = time.perf_counter()
    answer = ""
    stream = await llm.async_client().chat.completions.create(
        model=settings.chat_model,
        messages=messages,
        stream=True,
        temperature=0.2,
        stream_options={"include_usage": True},
        extra_body=settings.chat_extra_body or None,
    )
    async for event in stream:
        if event.usage:
            stats["prompt_tokens"] = event.usage.prompt_tokens
            stats["completion_tokens"] = event.usage.completion_tokens
            details = getattr(event.usage, "completion_tokens_details", None)
            if details is not None and getattr(details, "reasoning_tokens", None):
                stats["reasoning_tokens"] = details.reasoning_tokens
        if not event.choices:
            continue
        delta = event.choices[0].delta.content or ""
        if delta:
            if not answer:
                stats["first_token_ms"] = round((time.perf_counter() - started) * 1000)
            answer += delta
            _emit("delta", {"text": delta})
    stats["generate_ms"] = round((time.perf_counter() - t_gen) * 1000)
    return {"answer": answer, "citations": citations, "stats": stats}


@lru_cache
def build_graph(with_answer: bool = True):
    g = StateGraph(RAGState)
    g.add_node("rewrite", rewrite)
    g.add_node("retrieve", retrieve_node)
    g.add_node("refine", refine)
    done = "generate" if with_answer else END
    if with_answer:
        g.add_node("generate", generate)
        g.add_edge("generate", END)
    g.add_edge(START, "rewrite")
    g.add_edge("rewrite", "retrieve")
    g.add_conditional_edges("retrieve", grade, {"refine": "refine", "done": done})
    g.add_conditional_edges("refine", after_refine, {"retrieve": "retrieve", "done": done})
    return g.compile(name="rag-answer" if with_answer else "rag-retrieve")
