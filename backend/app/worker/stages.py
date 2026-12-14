"""入库阶段：校验 → 解析 → 图片描述 → 切块 → 上下文增强 → 向量化 → 写索引。

每个阶段都在循环里调用 ``ctx.report()``，因此任意阶段都能在几秒内响应"取消"。
"""

import hashlib
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

from loguru import logger
from sqlalchemy import delete, select

from app.core.config import get_settings
from app.ingest.chunking import build_chunks, document_title, embedding_text
from app.ingest.parsers import Block, ParsedDocument, parse_file
from app.models import Chunk, ChunkContextCache, ImageCaption
from app.services import llm, sparse, storage, vector_store
from app.worker.pipeline import IngestContext, Stage, validate_file


def kb_option(ctx: IngestContext, key: str, default):
    """知识库级配置优先于全局配置，便于在同一套服务上对比不同入库策略（评测用）。"""
    config = ctx.document.knowledge_base.config or {}
    return config.get(key, default)


def parse_stage(ctx: IngestContext) -> None:
    doc = ctx.document
    mode = kb_option(ctx, "pdf_parser", get_settings().pdf_parser)
    parsed = parse_file(
        Path(doc.storage_path), doc.file_type, progress=lambda f: ctx.report(f, "解析文档"), pdf_mode=mode
    )
    ctx.stats["pdf_parser"] = mode if doc.file_type == "pdf" else None
    ctx.data["parsed"] = parsed
    doc.page_count = parsed.page_count
    # 解析器自己的统计先放，通用统计后放：同名键以通用统计为准（不能用 **展开，重名会直接报错）
    ctx.stats.update(parsed.stats)
    ctx.stats.update(
        pages=parsed.page_count,
        blocks=len(parsed.blocks),
        tables=sum(b.kind == "table" for b in parsed.blocks),
    )
    route = ""
    if parsed.stats.get("pages_docling"):
        labels = {
            "table": "表格",
            "numeric_table": "数字报表",
            "scanned": "扫描",
            "multi_column": "多栏",
            "forced": "强制",
        }
        reasons = "、".join(
            f"{labels.get(k, k)} {v}" for k, v in parsed.stats.get("route_reasons", {}).items()
        )
        route = f"（Docling {parsed.stats['pages_docling']} 页：{reasons}）"
    elif parsed.stats.get("parser") == "mineru":
        ocr = "，文字层乱码已改用 OCR" if parsed.stats.get("text_layer_garbled") else ""
        took = (
            "复用缓存" if parsed.stats.get("mineru_cached") else f"{parsed.stats.get('mineru_sec', '?')} 秒"
        )
        route = f"（MinerU {took}{ocr}）"
    elif parsed.stats.get("mineru_error"):
        route = "（MinerU 不可用，已改用快速解析）"
    elif parsed.stats.get("docling_unavailable"):
        route = f"（Docling 不可用：{parsed.stats['docling_unavailable']}）"
    pages = f"{parsed.page_count} 页{route}，" if parsed.page_count else ""
    ctx.report(1.0, f"解析完成：{pages}{len(parsed.blocks)} 个内容块，表格 {ctx.stats['tables']} 个")


def _keep_image(block: Block) -> bool:
    s = get_settings()
    img = block.image
    if img is None:
        return False
    if img.area_ratio < s.image_min_area_ratio:
        return False
    return not (img.width and img.height and min(img.width, img.height) < s.image_min_side_px)


def _image_context(blocks: list[Block]) -> dict[int, str]:
    """每个图片块的上下文：所在章节 + 解析器找到的图表标题 / 资料来源，帮助 VLM 理解图的主题和单位。"""
    context, current = {}, ""
    for i, b in enumerate(blocks):
        if b.kind == "heading":
            current = b.text
        elif b.kind == "image":
            context[i] = " / ".join(x for x in (current, b.caption) if x)
    return context


def caption_stage(ctx: IngestContext) -> None:
    settings = get_settings()
    parsed: ParsedDocument = ctx.data["parsed"]
    image_idx = [i for i, b in enumerate(parsed.blocks) if b.kind == "image"]
    kept = [i for i in image_idx if _keep_image(parsed.blocks[i])]
    ctx.stats.update(images_total=len(image_idx), images_filtered=len(image_idx) - len(kept))
    if not kept:
        ctx.report(1.0, "没有需要描述的图片")
        return

    # 按内容哈希去重，并复用历史描述（跨文档、跨知识库）
    by_sha: dict[str, list[int]] = {}
    for i in kept:
        by_sha.setdefault(parsed.blocks[i].image.sha256, []).append(i)
    # 缓存键带上模型和提示词版本：换模型或改提示后旧描述自动失效（v2：关闭思考模式、放宽 max_tokens）
    cache_key = f"{settings.vlm_model}#{llm.CAPTION_VERSION}"
    cached = {
        row.sha256: row.caption
        for row in ctx.session.scalars(
            select(ImageCaption).where(ImageCaption.sha256.in_(list(by_sha)), ImageCaption.model == cache_key)
        )
    }
    todo = [sha for sha in by_sha if sha not in cached]
    ctx.stats.update(images_unique=len(by_sha), images_cached=len(by_sha) - len(todo))

    captions = dict(cached)
    if todo and not (kb_option(ctx, "vlm_enabled", settings.vlm_enabled) and settings.llm_api_key):
        ctx.stats["vlm_skipped"] = "未启用 VLM 或未配置 API Key"
        todo = []

    if todo:
        context = _image_context(parsed.blocks)
        failed = 0
        done = 0
        executor = ThreadPoolExecutor(max_workers=settings.vlm_concurrency)
        try:
            futures = {}
            for sha in todo:
                first = by_sha[sha][0]
                img = parsed.blocks[first].image
                futures[executor.submit(llm.caption_image, img.data, img.mime, context.get(first))] = sha
            pending = set(futures)
            while pending:
                finished, pending = wait(pending, timeout=2, return_when=FIRST_COMPLETED)
                for fut in finished:
                    sha = futures[fut]
                    try:
                        captions[sha] = fut.result()
                        ctx.session.merge(ImageCaption(sha256=sha, model=cache_key, caption=captions[sha]))
                    except Exception as exc:  # noqa: BLE001 - 单张图失败不影响整份文档
                        failed += 1
                        logger.warning(f"图片描述失败 {sha[:12]}: {exc}")
                    done += 1
                # 每轮都上报一次（即使这轮没有完成的），以便及时响应取消
                ctx.report(done / len(todo), f"图片描述 {done}/{len(todo)}")
        finally:
            executor.shutdown(wait=False, cancel_futures=True)
        ctx.stats.update(vlm_calls=len(todo), vlm_failed=failed)

    for sha, indices in by_sha.items():
        caption = captions.get(sha) or ""
        if caption:  # 有效描述的图片保存原图，问答时可以带原图回看、前端可以显示
            try:
                storage.save_image(sha, parsed.blocks[indices[0]].image.data)
            except OSError as exc:
                logger.warning(f"保存图片失败 {sha[:12]}: {exc}")
        for i in indices:
            parsed.blocks[i].text = f"[图片] {caption}" if caption else ""
    ctx.stats["images_described"] = sum(1 for sha in by_sha if captions.get(sha))
    st = ctx.stats
    ctx.report(
        1.0,
        f"图片描述完成：共 {st['images_total']} 张，过滤小图 {st['images_filtered']}，"
        f"复用缓存 {st['images_cached']}，调用 VLM {st.get('vlm_calls', 0)} 次，有效描述 {st['images_described']}",
    )


def chunk_stage(ctx: IngestContext) -> None:
    settings = get_settings()
    parsed: ParsedDocument = ctx.data["parsed"]
    parents = build_chunks(
        parsed.blocks, settings.parent_chunk_chars, settings.child_chunk_chars, settings.child_chunk_overlap
    )
    session, doc = ctx.session, ctx.document
    session.execute(delete(Chunk).where(Chunk.document_id == doc.id))

    children: list[tuple[Chunk, str]] = []
    family: list[tuple[Chunk, list[Chunk]]] = []
    for p in parents:
        parent = Chunk(
            document_id=doc.id,
            level="parent",
            heading=p.heading or None,
            content=p.content,
            page_start=p.page_start,
            page_end=p.page_end,
        )
        session.add(parent)
        session.flush()
        kids: list[Chunk] = []
        family.append((parent, kids))
        for c in p.children:
            child = Chunk(
                document_id=doc.id,
                parent_id=parent.id,
                level="child",
                source_type=c.source_type,
                heading=p.heading or None,
                content=c.content,
                page_start=c.page_start,
                page_end=c.page_end,
                image_sha256=c.image_sha256,
            )
            session.add(child)
            kids.append(child)
            children.append((child, p.heading))
    session.flush()
    if not children:
        raise ValueError("没有解析出任何文本内容（可能是扫描件且未启用 VLM）")
    ctx.data["children"] = children
    ctx.data["family"] = family
    ctx.stats.update(parent_chunks=len(parents), child_chunks=len(children))
    ctx.report(1.0, f"切块完成：{len(parents)} 个父块，{len(children)} 个子块")


def context_stage(ctx: IngestContext) -> None:
    """上下文增强：每个父块调用一次 LLM，说明写到父块和它的所有子块上（只用于检索，不改原文）。"""
    settings = get_settings()
    family: list[tuple[Chunk, list[Chunk]]] = ctx.data.get("family") or []
    if not family:
        return
    if not (kb_option(ctx, "chunk_context", settings.chunk_context_enabled) and settings.llm_api_key):
        ctx.stats["context_skipped"] = True
        ctx.report(1.0, "未启用上下文增强")
        return

    if kb_option(ctx, "chunk_context_scope", settings.chunk_context_scope) != "all":
        family = [(p, kids) for p, kids in family if any(k.source_type == "table" for k in kids)]
        if not family:
            ctx.report(1.0, "没有表格，跳过上下文增强")
            return

    title = document_title(ctx.document.filename)
    version = f"{settings.chunk_context_model or settings.chat_model}#{llm.CONTEXT_VERSION}"
    keys = [
        hashlib.sha256(f"{version}\n{title}\n{p.heading or ''}\n{p.content}".encode()).hexdigest()
        for p, _ in family
    ]
    cached = {
        row.key: row.context
        for row in ctx.session.scalars(select(ChunkContextCache).where(ChunkContextCache.key.in_(set(keys))))
    }
    contexts: dict[str, str] = dict(cached)
    todo = {k: p for k, (p, _) in zip(keys, family, strict=True) if k not in cached}
    failed = done = 0
    if todo:
        executor = ThreadPoolExecutor(max_workers=settings.chunk_context_concurrency)
        try:
            futures = {
                executor.submit(llm.contextualize, title, p.heading or "", p.content): k
                for k, p in todo.items()
            }
            pending = set(futures)
            while pending:
                finished, pending = wait(pending, timeout=2, return_when=FIRST_COMPLETED)
                for fut in finished:
                    key = futures[fut]
                    try:
                        text = fut.result()
                        if text:
                            contexts[key] = text
                            ctx.session.merge(ChunkContextCache(key=key, context=text))
                    except Exception as exc:  # noqa: BLE001 - 单块失败只是少一句说明，不影响入库
                        failed += 1
                        logger.warning(f"上下文生成失败: {exc}")
                    done += 1
                ctx.report(done / len(todo), f"上下文增强 {done}/{len(todo)}")
        finally:
            executor.shutdown(wait=False, cancel_futures=True)

    for key, (parent, kids) in zip(keys, family, strict=True):
        text = contexts.get(key)
        if text:
            parent.context = text
            for kid in kids:
                kid.context = text
    ctx.session.flush()
    ctx.stats.update(context_calls=len(todo), context_cached=len(cached), context_failed=failed)
    ctx.report(
        1.0,
        f"上下文增强完成：{len(family)} 个父块，复用缓存 {len(cached)}，调用 LLM {len(todo)} 次，失败 {failed}",
    )


def embed_stage(ctx: IngestContext) -> None:
    settings = get_settings()
    children: list[tuple[Chunk, str]] = ctx.data["children"]
    title = document_title(ctx.document.filename)
    texts = [
        embedding_text(heading, chunk.content, title, chunk.context or "") for chunk, heading in children
    ]
    vectors: list[list[float]] = []
    batch = settings.embedding_batch_size
    for start in range(0, len(texts), batch):
        vectors.extend(llm.embed(texts[start : start + batch]))
        ctx.report(len(vectors) / len(texts), f"向量化 {len(vectors)}/{len(texts)}")
    ctx.data["dense"] = vectors
    ctx.data["sparse"] = [sparse.document_vector(t) for t in texts]
    ctx.stats["embedding_calls"] = (len(texts) + batch - 1) // batch


def index_stage(ctx: IngestContext) -> None:
    settings = get_settings()
    doc = ctx.document
    children: list[tuple[Chunk, str]] = ctx.data["children"]
    vector_store.ensure_collection(doc.kb_id, settings.embedding_dim)
    vector_store.delete_document(doc.kb_id, doc.id)  # 重新入库时先清掉旧向量
    points = [
        (
            chunk.id,
            dense,
            sp,
            {
                "document_id": doc.id,
                "chunk_id": chunk.id,
                "parent_id": chunk.parent_id,
                "source_type": chunk.source_type,
                "page_start": chunk.page_start,
                "page_end": chunk.page_end,
            },
        )
        for (chunk, _), dense, sp in zip(children, ctx.data["dense"], ctx.data["sparse"], strict=True)
    ]
    vector_store.upsert_chunks(doc.kb_id, points)
    doc.chunk_count = len(children)
    ctx.report(1.0, f"已写入 {len(points)} 个向量")


INGEST_STAGES: list[Stage] = [
    ("validate", 0.02, validate_file),
    ("parse", 0.2, parse_stage),
    ("caption", 0.35, caption_stage),
    ("chunk", 0.03, chunk_stage),
    ("context", 0.2, context_stage),
    ("embed", 0.15, embed_stage),
    ("index", 0.1, index_stage),
]
