from pathlib import Path

from fastapi import APIRouter, HTTPException, Query, UploadFile, status
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from loguru import logger
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.api.deps import DB, CurrentUser, get_owned_kb
from app.core.config import get_settings
from app.models import Chunk, Document, DocumentStatus, IngestJob, JobStatus, User, utcnow
from app.schemas import ChunkOut, ChunkPage, DocumentOut, IngestJobOut
from app.services import storage, tasks_client, vector_store
from app.services.storage import UploadTooLarge, save_upload

router = APIRouter(tags=["documents"])


def _to_out(doc: Document) -> DocumentOut:
    out = DocumentOut.model_validate(doc)
    if doc.jobs:
        out.latest_job = IngestJobOut.model_validate(max(doc.jobs, key=lambda j: j.id))
    return out


async def _get_owned_doc(db: AsyncSession, doc_id: int, user: User) -> Document:
    # populate_existing：Worker 在另一个进程里更新了状态，这里要读到最新值而不是会话缓存
    doc = await db.scalar(
        select(Document)
        .where(Document.id == doc_id)
        .options(selectinload(Document.jobs))
        .execution_options(populate_existing=True)
    )
    if doc is None:
        raise HTTPException(status_code=404, detail="文档不存在")
    await get_owned_kb(db, doc.kb_id, user)
    return doc


async def _start_job(db: AsyncSession, doc: Document) -> IngestJob:
    job = IngestJob(document_id=doc.id)
    db.add(job)
    doc.status = DocumentStatus.pending
    await db.commit()
    try:
        job.celery_task_id = tasks_client.enqueue_ingest(job.id)
    except Exception as exc:  # noqa: BLE001 - broker 不可用时把任务标记失败，而不是留一个永远 queued 的任务
        logger.exception("投递入库任务失败")
        job.status = JobStatus.failed
        job.message = f"任务投递失败: {exc}"[:2000]
        job.finished_at = utcnow()
        doc.status = DocumentStatus.failed
    await db.commit()
    return job


@router.get("/knowledge-bases/{kb_id}/documents", response_model=list[DocumentOut])
async def list_documents(kb_id: int, db: DB, user: CurrentUser) -> list[DocumentOut]:
    await get_owned_kb(db, kb_id, user)
    docs = await db.scalars(
        select(Document)
        .where(Document.kb_id == kb_id)
        .options(selectinload(Document.jobs))
        .order_by(Document.id.desc())
    )
    return [_to_out(d) for d in docs]


@router.post(
    "/knowledge-bases/{kb_id}/documents", response_model=DocumentOut, status_code=status.HTTP_201_CREATED
)
async def upload_document(kb_id: int, file: UploadFile, db: DB, user: CurrentUser) -> DocumentOut:
    await get_owned_kb(db, kb_id, user)
    settings = get_settings()
    filename = Path(file.filename or "").name
    suffix = Path(filename).suffix.lower()
    if suffix not in settings.allowed_extensions:
        raise HTTPException(status_code=415, detail=f"不支持的文件类型: {suffix or '无扩展名'}")

    try:
        path, size, sha256 = await save_upload(file, kb_id)
    except UploadTooLarge as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from None

    # 同一知识库内按内容去重：文件名不同但内容相同也视为重复
    existing = await db.scalar(select(Document).where(Document.kb_id == kb_id, Document.sha256 == sha256))
    if existing is not None:
        path.unlink(missing_ok=True)
        raise HTTPException(status_code=409, detail=f"知识库中已有相同内容的文件：{existing.filename}")

    doc = Document(
        kb_id=kb_id,
        filename=filename,
        storage_path=str(path),
        file_type=suffix.lstrip("."),
        file_size=size,
        sha256=sha256,
    )
    db.add(doc)
    try:
        await db.flush()
    except IntegrityError:
        await db.rollback()
        path.unlink(missing_ok=True)
        raise HTTPException(status_code=409, detail="知识库中已有相同内容的文件") from None
    await _start_job(db, doc)
    return _to_out(await _get_owned_doc(db, doc.id, user))


@router.get("/documents/{doc_id}", response_model=DocumentOut)
async def get_document(doc_id: int, db: DB, user: CurrentUser) -> DocumentOut:
    return _to_out(await _get_owned_doc(db, doc_id, user))


_MEDIA_TYPES = {
    "pdf": "application/pdf",
    "png": "image/png",
    "jpg": "image/jpeg",
    "jpeg": "image/jpeg",
    "txt": "text/plain; charset=utf-8",
    "md": "text/markdown; charset=utf-8",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
}


@router.get("/documents/{doc_id}/file")
async def download_document(doc_id: int, db: DB, user: CurrentUser) -> FileResponse:
    """源文件。PDF / 图片 / 文本以 inline 返回，浏览器可直接预览（前端带上 #page=N 跳到引用页）。"""
    doc = await _get_owned_doc(db, doc_id, user)
    path = Path(doc.storage_path)
    if not path.exists():
        raise HTTPException(status_code=404, detail="源文件不存在")
    media = _MEDIA_TYPES.get(doc.file_type.lower(), "application/octet-stream")
    inline = media.startswith(("application/pdf", "image/", "text/"))
    return FileResponse(
        path,
        media_type=media,
        filename=doc.filename,
        content_disposition_type="inline" if inline else "attachment",
    )


@router.get("/documents/{doc_id}/chunks", response_model=ChunkPage)
async def list_chunks(
    doc_id: int,
    db: DB,
    user: CurrentUser,
    source_type: str | None = Query(None, pattern="^(text|table|image)$"),
    q: str | None = Query(None, max_length=200),
    page: int = Query(1, ge=1),
    size: int = Query(20, ge=1, le=100),
) -> ChunkPage:
    """查看文档的切片（子块，即实际被检索的单元），按阅读顺序；可按类型筛选、按关键词搜索。"""
    await _get_owned_doc(db, doc_id, user)
    base = select(Chunk).where(Chunk.document_id == doc_id, Chunk.level == "child")
    counts = dict(
        (
            await db.execute(
                base.with_only_columns(Chunk.source_type, func.count()).group_by(Chunk.source_type)
            )
        ).all()
    )
    if source_type:
        base = base.where(Chunk.source_type == source_type)
    if q:
        base = base.where(Chunk.content.contains(q) | Chunk.heading.contains(q))
    total = await db.scalar(base.with_only_columns(func.count()))
    rows = await db.scalars(base.order_by(Chunk.id).offset((page - 1) * size).limit(size))
    return ChunkPage(total=total or 0, counts=counts, items=[ChunkOut.model_validate(c) for c in rows])


@router.get("/chunks/{chunk_id}", response_model=ChunkOut)
async def get_chunk(chunk_id: int, db: DB, user: CurrentUser) -> Chunk:
    """单个切块（前端用它查看子块所属的父块，即回答时实际给大模型的上下文）。"""
    chunk = await db.get(Chunk, chunk_id)
    if chunk is None:
        raise HTTPException(status_code=404, detail="切块不存在")
    await _get_owned_doc(db, chunk.document_id, user)
    return chunk


@router.get("/chunks/{chunk_id}/image")
async def get_chunk_image(chunk_id: int, db: DB, user: CurrentUser) -> FileResponse:
    """图片切块对应的原图（MinerU 裁出的图表 / 页面区域截图）。"""
    chunk = await db.get(Chunk, chunk_id)
    if chunk is None or not chunk.image_sha256:
        raise HTTPException(status_code=404, detail="该切块没有图片")
    await _get_owned_doc(db, chunk.document_id, user)
    path = storage.image_path(chunk.image_sha256)
    if not path.exists():
        raise HTTPException(status_code=404, detail="图片文件不存在（重新入库后可恢复）")
    with path.open("rb") as fh:
        head = fh.read(8)
    return FileResponse(path, media_type=storage.image_mime(head))


@router.post("/documents/{doc_id}/reingest", response_model=DocumentOut)
async def reingest_document(doc_id: int, db: DB, user: CurrentUser) -> DocumentOut:
    """重新入库：用于失败、取消后重试，或换了解析配置后重建。"""
    doc = await _get_owned_doc(db, doc_id, user)
    if any(not j.status.is_finished for j in doc.jobs):
        raise HTTPException(status_code=409, detail="该文档已有进行中的入库任务")
    await _start_job(db, doc)
    return _to_out(await _get_owned_doc(db, doc_id, user))


@router.delete("/documents/{doc_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_document(doc_id: int, db: DB, user: CurrentUser) -> None:
    doc = await _get_owned_doc(db, doc_id, user)
    if any(not j.status.is_finished for j in doc.jobs):
        raise HTTPException(status_code=409, detail="请先取消进行中的入库任务")
    kb_id, path = doc.kb_id, Path(doc.storage_path)
    await db.delete(doc)
    await db.commit()
    try:
        await run_in_threadpool(vector_store.delete_document, kb_id, doc_id)
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"删除文档向量失败 doc={doc_id}: {exc}")
    path.unlink(missing_ok=True)


async def _get_owned_job(db: AsyncSession, job_id: int, user: User) -> IngestJob:
    job = await db.get(IngestJob, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="任务不存在")
    await _get_owned_doc(db, job.document_id, user)
    return job


@router.get("/jobs/{job_id}", response_model=IngestJobOut)
async def get_job(job_id: int, db: DB, user: CurrentUser) -> IngestJob:
    return await _get_owned_job(db, job_id, user)


@router.post("/jobs/{job_id}/cancel", response_model=IngestJobOut)
async def cancel_job(job_id: int, db: DB, user: CurrentUser) -> IngestJob:
    """取消入库任务。

    - 排队中：直接撤销 Celery 任务并标记为已取消；
    - 运行中：只设置取消标记，流水线在下一次进度上报时退出并清理已写入的向量。
    """
    job = await _get_owned_job(db, job_id, user)
    if job.status.is_finished:
        raise HTTPException(status_code=409, detail=f"任务已结束（{job.status.value}），无法取消")
    job.cancel_requested = True
    if job.status == JobStatus.queued:
        tasks_client.revoke(job.celery_task_id)
        job.status = JobStatus.cancelled
        job.message = "已取消"
        job.finished_at = utcnow()
        doc = await db.get(Document, job.document_id)
        doc.status = DocumentStatus.cancelled
    else:
        job.message = "正在取消…"
    await db.commit()
    await db.refresh(job)
    return job
