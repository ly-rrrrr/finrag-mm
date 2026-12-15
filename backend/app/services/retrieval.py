"""检索：稠密 + 稀疏混合召回（Qdrant RRF）→ Rerank 精排 → 父块回填。

支持多查询召回：改写出的子查询各自召回，候选按名次交替合并去重，再统一用原问题精排。
"""

import asyncio
import time
from dataclasses import asdict, dataclass

from fastapi.concurrency import run_in_threadpool
from loguru import logger
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.ingest.chunking import document_title, embedding_text
from app.models import Chunk, Document, KnowledgeBase
from app.services import llm, sparse, vector_store


@dataclass
class Hit:
    """一条检索结果。content 是命中的子块，context 是回填后交给大模型的父块。"""

    chunk_id: int
    parent_id: int | None
    document_id: int
    filename: str
    heading: str | None
    source_type: str
    page_start: int | None
    page_end: int | None
    content: str
    context: str
    score: float
    image_sha256: str | None = None
    summary: str | None = None  # 入库时 LLM 给父块写的说明（这是哪张表、什么口径），生成时一起给大模型

    def to_dict(self) -> dict:
        return asdict(self)


async def _recall(kb_id: int, query: str, mode: str, limit: int) -> list:
    dense = await llm.aembed_query(query) if mode != "sparse" else None
    sparse_vec = sparse.query_vector(query) if mode != "dense" else ([], [])
    return await run_in_threadpool(vector_store.hybrid_search, kb_id, dense, sparse_vec, limit, limit)


def _diversify(selected: list, top_n: int) -> list:
    """同一个父块只留排名最高的子块。

    同一父块的多个子块回填后是同一段上下文，占着 8 个名额却只提供一份信息
    （vidore-79 曾有 7 个名额都来自第 144 页），去重后名额留给其他页。
    """
    out, seen = [], set()
    for item in selected:
        chunk = item[0][0]
        key = chunk.parent_id or chunk.id
        if key in seen:
            continue
        seen.add(key)
        out.append(item)
        if len(out) >= top_n:
            break
    return out


def _interleave(results: list[list], limit: int) -> list:
    """多路召回结果按名次交替合并：每路的第 1 名优先，再第 2 名……同一个点只保留一次。"""
    merged, seen = [], set()
    for rank in range(max((len(r) for r in results), default=0)):
        for points in results:
            if rank < len(points) and points[rank].id not in seen:
                seen.add(points[rank].id)
                merged.append(points[rank])
    return merged[:limit]


async def _kb_config(db: AsyncSession, kb_id: int) -> dict:
    return (await db.scalar(select(KnowledgeBase.config).where(KnowledgeBase.id == kb_id))) or {}


def _int_option(config: dict, key: str, lo: int, hi: int) -> int | None:
    value = config.get(key)
    if isinstance(value, int) and not isinstance(value, bool) and lo <= value <= hi:
        return value
    if value is not None:
        logger.warning("知识库配置 {}={!r} 无效（应为 {}–{} 的整数），使用默认值", key, value, lo, hi)
    return None


async def retrieve(
    db: AsyncSession,
    kb_id: int,
    query: str,
    top_n: int | None = None,
    mode: str = "hybrid",
    rerank: bool = True,
    extra_queries: list[str] | None = None,
    candidates: int | None = None,
    rerank_model: str | None = None,
    dedupe: bool | None = None,
) -> tuple[list[Hit], dict]:
    """mode: hybrid（稠密 + 稀疏 RRF）| dense | sparse；rerank=False 时直接取融合排序的前 top_n（消融实验用）。

    extra_queries：额外的检索查询（改写 / 拆分出的子问题），与 query 一起召回，精排仍以 query 为准。
    """
    settings = get_settings()
    kb_config = await _kb_config(db, kb_id)
    # 优先级：请求参数 > 知识库配置 > 环境变量（RERANK_TOP_N / RETRIEVE_CANDIDATES）
    top_n = top_n or _int_option(kb_config, "top_n", 1, 50) or settings.rerank_top_n
    candidates = candidates or _int_option(kb_config, "candidates", 1, 200)
    stats: dict = {"mode": mode, "rerank": rerank, "top_n": top_n}
    if rerank:
        stats["rerank_model"] = rerank_model or settings.rerank_model  # 评测报告里核对实际用的模型
    queries = [query, *[q for q in extra_queries or [] if q and q != query]]
    if len(queries) > 1:
        stats["queries"] = queries

    t0 = time.perf_counter()
    limit = candidates or settings.retrieve_candidates
    results = await asyncio.gather(*(_recall(kb_id, q, mode, limit) for q in queries))
    points = _interleave(list(results), limit * 2 if len(queries) > 1 else limit)
    stats["retrieve_ms"] = round((time.perf_counter() - t0) * 1000)
    stats["candidates"] = len(points)
    if not points:
        return [], stats

    ids = [int(p.id) for p in points]
    # 只认文档当前上线的版本：新版本构建中、或旧版本还没清理完的点都在这里被过滤掉
    rows = (
        await db.execute(
            select(Chunk, Document.filename)
            .join(Document)
            .where(Chunk.id.in_(ids), Chunk.version == Document.version)
        )
    ).all()
    by_id = {chunk.id: (chunk, filename) for chunk, filename in rows}
    # 保持 RRF 顺序；向量库里可能残留已删除文档 / 非线上版本的点，这里顺便过滤
    ordered = [(by_id[i][0], by_id[i][1], p.score) for i, p in zip(ids, points, strict=True) if i in by_id]
    # 精排前的召回顺序（只记文件和页码），评测用它区分「召回漏了」还是「精排排掉了」
    stats["recall"] = [{"file": f, "pages": [c.page_start, c.page_end]} for c, f, _ in ordered]

    t1 = time.perf_counter()
    if not rerank:
        selected = [(item, item[2]) for item in ordered]
    else:
        try:
            ranked = await llm.arerank(
                query,
                [
                    embedding_text(c.heading or "", c.content, document_title(f), c.context or "")
                    for c, f, _ in ordered
                ],
                top_n=len(ordered),  # 全部打分，去重后再截 top_n
                model=rerank_model,
            )
            selected = [(ordered[i], score) for i, score in ranked]
        except Exception as exc:  # noqa: BLE001 - Rerank 不可用时退化为 RRF 排序，问答不中断
            logger.warning(f"Rerank 失败，使用 RRF 排序: {exc}")
            stats["rerank_error"] = str(exc)[:200]
            selected = [(item, item[2]) for item in ordered]
    stats["rerank_ms"] = round((time.perf_counter() - t1) * 1000)
    dedupe = settings.dedupe_parents if dedupe is None else dedupe
    selected = _diversify(selected, top_n) if dedupe else selected[:top_n]

    parent_ids = {c.parent_id for (c, _, _), _ in selected if c.parent_id}
    parents = (
        {p.id: p for p in (await db.scalars(select(Chunk).where(Chunk.id.in_(parent_ids)))).all()}
        if parent_ids
        else {}
    )

    hits = []
    for (chunk, filename, _), score in selected:
        parent = parents.get(chunk.parent_id)
        hits.append(
            Hit(
                chunk_id=chunk.id,
                parent_id=chunk.parent_id,
                document_id=chunk.document_id,
                filename=filename,
                heading=chunk.heading,
                source_type=chunk.source_type,
                page_start=chunk.page_start,
                page_end=chunk.page_end,
                content=chunk.content,
                context=parent.content if parent else chunk.content,
                score=round(score, 4),
                image_sha256=chunk.image_sha256,
                summary=(parent.context if parent else chunk.context) or None,
            )
        )
    return hits, stats


def build_context(hits: list[Hit], max_chars: int) -> list[Hit]:
    """按排名取父块拼上下文：同一父块只放一次，总长不超过 max_chars。"""
    chosen: list[Hit] = []
    seen: set[int] = set()
    total = 0
    for hit in hits:
        key = hit.parent_id or hit.chunk_id
        if key in seen:
            continue
        if chosen and total + len(hit.context) > max_chars:
            continue
        seen.add(key)
        chosen.append(hit)
        total += len(hit.context)
    return chosen
