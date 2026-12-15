import shutil

from fastapi import APIRouter, status
from fastapi.concurrency import run_in_threadpool
from loguru import logger
from sqlalchemy import func, select

from app.api.deps import DB, CurrentUser, get_owned_kb
from app.core.config import get_settings
from app.models import Document, KnowledgeBase
from app.schemas import KnowledgeBaseCreate, KnowledgeBaseOut, KnowledgeBaseUpdate
from app.services import vector_store

router = APIRouter(prefix="/knowledge-bases", tags=["knowledge-bases"])


def _to_out(kb: KnowledgeBase, document_count: int) -> KnowledgeBaseOut:
    out = KnowledgeBaseOut.model_validate(kb)
    out.document_count = document_count
    return out


@router.get("", response_model=list[KnowledgeBaseOut])
async def list_kbs(db: DB, user: CurrentUser) -> list[KnowledgeBaseOut]:
    doc_count = (
        select(func.count(Document.id))
        .where(Document.kb_id == KnowledgeBase.id)
        .correlate(KnowledgeBase)
        .scalar_subquery()
    )
    rows = await db.execute(
        select(KnowledgeBase, doc_count)
        .where(KnowledgeBase.owner_id == user.id)
        .order_by(KnowledgeBase.id.desc())
    )
    return [_to_out(kb, count) for kb, count in rows.all()]


@router.post("", response_model=KnowledgeBaseOut, status_code=status.HTTP_201_CREATED)
async def create_kb(body: KnowledgeBaseCreate, db: DB, user: CurrentUser) -> KnowledgeBaseOut:
    kb = KnowledgeBase(name=body.name, description=body.description, config=body.config, owner_id=user.id)
    db.add(kb)
    await db.commit()
    await db.refresh(kb)
    return _to_out(kb, 0)


@router.get("/{kb_id}", response_model=KnowledgeBaseOut)
async def get_kb(kb_id: int, db: DB, user: CurrentUser) -> KnowledgeBaseOut:
    kb = await get_owned_kb(db, kb_id, user)
    count = await db.scalar(select(func.count(Document.id)).where(Document.kb_id == kb.id))
    return _to_out(kb, count or 0)


@router.patch("/{kb_id}", response_model=KnowledgeBaseOut)
async def update_kb(kb_id: int, body: KnowledgeBaseUpdate, db: DB, user: CurrentUser) -> KnowledgeBaseOut:
    kb = await get_owned_kb(db, kb_id, user)
    changes = body.model_dump(exclude_unset=True)
    if (patch := changes.pop("config", None)) is not None:
        config = {**(kb.config or {}), **patch}
        kb.config = {k: v for k, v in config.items() if v is not None}
    for key, value in changes.items():
        setattr(kb, key, value)
    await db.commit()
    await db.refresh(kb)
    count = await db.scalar(select(func.count(Document.id)).where(Document.kb_id == kb.id))
    return _to_out(kb, count or 0)


@router.delete("/{kb_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_kb(kb_id: int, db: DB, user: CurrentUser) -> None:
    kb = await get_owned_kb(db, kb_id, user)
    await db.delete(kb)
    await db.commit()
    # 数据库删除成功后再清理向量和文件；这两步失败只会留下孤儿数据，不会出现“库里有记录但向量没了”
    try:
        await run_in_threadpool(vector_store.drop_collection, kb_id)
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"删除向量集合失败 kb={kb_id}: {exc}")
    shutil.rmtree(get_settings().upload_dir / str(kb_id), ignore_errors=True)
