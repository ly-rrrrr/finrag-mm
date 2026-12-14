"""问答入口：读历史 → 运行自适应 RAG 图（app.services.rag_graph）→ 把回答与引用存库。

以事件流形式产出：progress（当前步骤）→ citations（引用）→ delta（逐段文本）→ done（消息 id 与耗时统计）；
出错时在 done 之前发 error，已生成的部分照常保存。
"""

import time
from collections.abc import AsyncIterator

from loguru import logger
from sqlalchemy import select

from app.core.config import get_settings
from app.db.session import get_async_sessionmaker
from app.models import Conversation, KnowledgeBase, Message
from app.schemas import RetrievalOptions
from app.services import tracing
from app.services.rag_graph import build_graph
from app.services.retrieval import Hit


async def search(
    kb_id: int, query: str, options: RetrievalOptions, user_id: int | None = None
) -> tuple[list[Hit], dict]:
    """只检索不生成：与问答走同一张图（含自适应补检），只是没有 generate 节点。"""
    t0 = time.perf_counter()
    with tracing.trace(
        "rag-search", input=query, user_id=str(user_id) if user_id else None, kb_id=kb_id
    ) as span:
        state = await build_graph(with_answer=False).ainvoke(
            {"kb_id": kb_id, "question": query, "options": options.model_dump(), "started_at": t0}
        )
        stats = state.get("stats", {})
        stats["total_ms"] = round((time.perf_counter() - t0) * 1000)
        span.update(output={"hits": len(state.get("hits", [])), "rounds": len(stats.get("rounds", []))})
    return state.get("hits", []), stats


async def answer_stream(
    conversation_id: int, question: str, options: RetrievalOptions | None = None
) -> AsyncIterator[tuple[str, dict]]:
    settings = get_settings()
    options = options or RetrievalOptions()
    t0 = time.perf_counter()
    async with get_async_sessionmaker()() as db:
        conv = await db.get(Conversation, conversation_id)
        kb = await db.get(KnowledgeBase, conv.kb_id)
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

        state = {
            "kb_id": conv.kb_id,
            "question": question,
            "history": [{"role": m.role, "content": m.content} for m in history],
            "options": options.model_dump(),
            "started_at": t0,
        }
        final: dict = {}
        answer = ""
        citations: list[dict] = []
        with tracing.trace(
            "rag-answer",
            input=question,
            session_id=f"conversation-{conversation_id}",
            user_id=str(kb.owner_id) if kb else None,
            kb_id=conv.kb_id,
        ) as span:
            try:
                async for mode, chunk in build_graph().astream(state, stream_mode=["custom", "values"]):
                    if mode == "values":
                        final = chunk
                        continue
                    event, data = chunk
                    if event == "citations":
                        citations = data["citations"]
                    elif event == "delta":
                        answer += data["text"]
                    yield event, data
                stats = dict(final.get("stats") or {})
            except Exception as exc:  # noqa: BLE001 - 把错误作为事件发给前端，并把已生成的部分存下来
                logger.exception("问答失败")
                stats = dict(final.get("stats") or {})
                stats["error"] = f"{type(exc).__name__}: {exc}"[:500]
                yield "error", {"message": stats["error"]}
            span.update(output=answer, metadata={"rounds": len(stats.get("rounds") or [])})

        stats.pop("recall", None)  # 召回明细只给检索接口和评测用，不存进消息
        stats["total_ms"] = round((time.perf_counter() - t0) * 1000)
        rounds = stats.get("rounds") or []
        logger.info(
            f"[conv {conversation_id}] 检索 {len(rounds)} 轮"
            + "".join(
                f"｜「{r['queries'][0][:30]}」"
                + (f"+ 子查询 {'；'.join(r['queries'][1:])[:60]}" if len(r["queries"]) > 1 else "")
                + f" 最高分 {r['top_score']}"
                for r in rounds
            )
            + f"｜上下文 {len(citations)} 段，首字 {stats.get('first_token_ms')}ms，总耗时 {stats['total_ms']}ms，"
            f"tokens {stats.get('prompt_tokens')}/{stats.get('completion_tokens')}"
            + ("（重排失败，已退回 RRF）" if "rerank_error" in stats else "")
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
