"""问答：（多轮时）改写问题 → 检索 → 拼上下文 → 流式生成，并把回答与引用存库。

以事件流形式产出：citations（引用）→ delta（逐段文本）→ done（消息 id 与耗时统计）。
"""

import time
from collections.abc import AsyncIterator

from loguru import logger
from sqlalchemy import select

from app.core.config import get_settings
from app.db.session import get_async_sessionmaker
from app.models import Conversation, Message
from app.schemas import RetrievalOptions
from app.services import llm
from app.services.retrieval import Hit, build_context, retrieve

SYSTEM_PROMPT = """你是金融文档问答助手。请只根据"参考资料"回答用户问题：
- 引用资料时在句末用 [编号] 标注来源，例如：营业收入为 3,375 亿元[1]。
- 数字、日期、单位必须与资料一致，不要自行推算资料中没有的数据；需要计算时写出计算过程。
- 如果资料不足以回答，直接说明"资料中没有找到相关信息"，不要编造。
- 用与问题相同的语言作答，简洁、有条理。"""

REWRITE_PROMPT = """根据对话历史，把用户的最新问题改写成一个可以独立检索的完整问题（补全指代和省略），只输出改写后的问题。

对话历史：
{history}

最新问题：{question}"""


def _format_sources(hits: list[Hit]) -> str:
    parts = []
    for i, h in enumerate(hits, start=1):
        pages = ""
        if h.page_start:
            pages = (
                f" 第{h.page_start}页" if h.page_start == h.page_end else f" 第{h.page_start}-{h.page_end}页"
            )
        heading = f" · {h.heading}" if h.heading else ""
        parts.append(f"[{i}] 《{h.filename}》{pages}{heading}\n{h.context}")
    return "\n\n".join(parts)


def citation_payload(hits: list[Hit]) -> list[dict]:
    return [{"index": i, **h.to_dict()} for i, h in enumerate(hits, start=1)]


async def _rewrite(question: str, history: list[Message]) -> str:
    if not history:
        return question
    text = "\n".join(f"{'用户' if m.role == 'user' else '助手'}：{m.content[:500]}" for m in history)
    try:
        resp = await llm.async_client().chat.completions.create(
            model=get_settings().chat_model,
            messages=[{"role": "user", "content": REWRITE_PROMPT.format(history=text, question=question)}],
            max_tokens=200,
            temperature=0,
        )
        rewritten = (resp.choices[0].message.content or "").strip()
        return rewritten or question
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"问题改写失败，使用原问题: {exc}")
        return question


async def answer_stream(
    conversation_id: int, question: str, options: RetrievalOptions | None = None
) -> AsyncIterator[tuple[str, dict]]:
    settings = get_settings()
    options = options or RetrievalOptions()
    t0 = time.perf_counter()
    async with get_async_sessionmaker()() as db:
        conv = await db.get(Conversation, conversation_id)
        history = list(
            (
                await db.scalars(
                    select(Message)
                    .where(Message.conversation_id == conversation_id)
                    .order_by(Message.id.desc())
                    .limit(settings.history_turns * 2)
                )
            ).all()
        )[::-1]
        db.add(Message(conversation_id=conversation_id, role="user", content=question))
        if not history:
            conv.title = question[:40]
        await db.commit()

        stats: dict = {}
        answer = ""
        citations: list[dict] = []
        try:
            query = await _rewrite(question, history)
            if query != question:
                stats["rewritten_query"] = query
            hits, retrieve_stats = await retrieve(
                db, conv.kb_id, query, options.top_n, mode=options.mode, rerank=options.rerank
            )
            stats.update(retrieve_stats)
            hits = build_context(hits, settings.max_context_chars)
            logger.info(
                f"[conv {conversation_id}] 检索「{query[:40]}」：候选 {stats.get('candidates', 0)} → 上下文 {len(hits)} 段，"
                f"检索 {stats.get('retrieve_ms')}ms，重排 {stats.get('rerank_ms')}ms"
                + ("（重排失败，已退回 RRF）" if "rerank_error" in stats else "")
            )
            citations = citation_payload(hits)
            yield "citations", {"citations": citations, "query": query}

            messages = [{"role": "system", "content": SYSTEM_PROMPT}]
            for m in history:
                messages.append({"role": m.role, "content": m.content})
            sources = _format_sources(hits) if hits else "（没有检索到相关资料）"
            messages.append({"role": "user", "content": f"参考资料：\n{sources}\n\n问题：{question}"})

            t_gen = time.perf_counter()
            stream = await llm.async_client().chat.completions.create(
                model=settings.chat_model,
                messages=messages,
                stream=True,
                temperature=0.2,
                stream_options={"include_usage": True},
            )
            async for event in stream:
                if event.usage:
                    stats["prompt_tokens"] = event.usage.prompt_tokens
                    stats["completion_tokens"] = event.usage.completion_tokens
                if not event.choices:
                    continue
                delta = event.choices[0].delta.content or ""
                if delta:
                    if not answer:
                        stats["first_token_ms"] = round((time.perf_counter() - t0) * 1000)
                    answer += delta
                    yield "delta", {"text": delta}
            stats["generate_ms"] = round((time.perf_counter() - t_gen) * 1000)
        except Exception as exc:  # noqa: BLE001 - 把错误作为事件发给前端，并把已生成的部分存下来
            logger.exception("问答失败")
            stats["error"] = f"{type(exc).__name__}: {exc}"[:500]
            yield "error", {"message": stats["error"]}

        stats["total_ms"] = round((time.perf_counter() - t0) * 1000)
        logger.info(
            f"[conv {conversation_id}] 回答完成：首字 {stats.get('first_token_ms')}ms，总耗时 {stats['total_ms']}ms，"
            f"tokens {stats.get('prompt_tokens')}/{stats.get('completion_tokens')}"
        )
        msg = Message(
            conversation_id=conversation_id,
            role="assistant",
            content=answer or ("（生成失败）" if "error" in stats else ""),
            citations=citations,
            stats=stats,
        )
        db.add(msg)
        await db.commit()
        yield "done", {"message_id": msg.id, "stats": stats}
