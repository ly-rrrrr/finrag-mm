import json

from fastapi import APIRouter, HTTPException, status
from fastapi.responses import StreamingResponse
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import DB, CurrentUser, get_owned_kb
from app.models import Conversation, Message, User
from app.schemas import AskRequest, ConversationCreate, ConversationOut, MessageOut, SearchRequest
from app.services.chat import answer_stream
from app.services.retrieval import retrieve

router = APIRouter(tags=["chat"])


async def _get_owned_conversation(db: AsyncSession, conv_id: int, user: User) -> Conversation:
    conv = await db.get(Conversation, conv_id)
    if conv is None or conv.user_id != user.id:
        raise HTTPException(status_code=404, detail="对话不存在")
    return conv


@router.get("/knowledge-bases/{kb_id}/conversations", response_model=list[ConversationOut])
async def list_conversations(kb_id: int, db: DB, user: CurrentUser) -> list[Conversation]:
    await get_owned_kb(db, kb_id, user)
    rows = await db.scalars(
        select(Conversation)
        .where(Conversation.kb_id == kb_id, Conversation.user_id == user.id)
        .order_by(Conversation.updated_at.desc())
    )
    return list(rows)


@router.post(
    "/knowledge-bases/{kb_id}/conversations",
    response_model=ConversationOut,
    status_code=status.HTTP_201_CREATED,
)
async def create_conversation(
    kb_id: int, body: ConversationCreate, db: DB, user: CurrentUser
) -> Conversation:
    await get_owned_kb(db, kb_id, user)
    conv = Conversation(kb_id=kb_id, user_id=user.id, title=body.title or "新对话")
    db.add(conv)
    await db.commit()
    await db.refresh(conv)
    return conv


@router.delete("/conversations/{conv_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_conversation(conv_id: int, db: DB, user: CurrentUser) -> None:
    conv = await _get_owned_conversation(db, conv_id, user)
    await db.delete(conv)
    await db.commit()


@router.get("/conversations/{conv_id}/messages", response_model=list[MessageOut])
async def list_messages(conv_id: int, db: DB, user: CurrentUser) -> list[Message]:
    await _get_owned_conversation(db, conv_id, user)
    rows = await db.scalars(select(Message).where(Message.conversation_id == conv_id).order_by(Message.id))
    return list(rows)


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@router.post("/conversations/{conv_id}/messages")
async def ask(conv_id: int, body: AskRequest, db: DB, user: CurrentUser) -> StreamingResponse:
    """提问并以 SSE 流式返回：citations → delta… → done（出错时先发 error）。"""
    await _get_owned_conversation(db, conv_id, user)

    async def events():
        async for event, data in answer_stream(conv_id, body.content.strip(), body.retrieval):
            yield _sse(event, data)

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/knowledge-bases/{kb_id}/search")
async def search(kb_id: int, body: SearchRequest, db: DB, user: CurrentUser) -> dict:
    """只检索不生成，用于调试召回效果和离线评测。"""
    await get_owned_kb(db, kb_id, user)
    hits, stats = await retrieve(db, kb_id, body.query, body.top_n, mode=body.mode, rerank=body.rerank)
    return {"hits": [h.to_dict() for h in hits], "stats": stats}
