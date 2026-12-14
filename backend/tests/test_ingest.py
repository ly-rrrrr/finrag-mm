from pathlib import Path

import pytest
from sqlalchemy import func, select

from app.db.session import get_sync_sessionmaker
from app.ingest.chunking import build_chunks, split_table, split_text
from app.ingest.parsers import Block, markdown_to_blocks, parse_file
from app.models import (
    Chunk,
    Document,
    DocumentStatus,
    ImageCaption,
    IngestJob,
    JobStatus,
    KnowledgeBase,
    User,
)
from app.services import vector_store
from app.worker.pipeline import run_pipeline
from app.worker.stages import INGEST_STAGES
from tests.samples import make_report_pdf


def test_markdown_to_blocks():
    md = "# 第一章\n\n正文第一段\n第一段续行\n\n## 1.1 小节\n\n|a|b|\n|---|---|\n|1|2|\n\n![](x.png)\n结尾"
    blocks = markdown_to_blocks(md, page=3)
    assert [(b.kind, b.level) for b in blocks] == [
        ("heading", 1),
        ("text", 0),
        ("heading", 2),
        ("table", 0),
        ("text", 0),
    ]
    assert blocks[1].text == "正文第一段 第一段续行"
    assert all(b.page == 3 for b in blocks)


def test_parse_pdf_extracts_headings_tables_and_images(tmp_path):
    parsed = parse_file(make_report_pdf(tmp_path / "r.pdf"), "pdf")
    kinds = [b.kind for b in parsed.blocks]
    assert parsed.page_count == 2
    assert "table" in kinds
    headings = [b.text for b in parsed.blocks if b.kind == "heading"]
    assert "第一节 经营情况" in headings and "1.1 收入与利润" in headings
    images = [b.image for b in parsed.blocks if b.kind == "image"]
    # 第二页的图表和 logo 与第一页是同一个图片对象，只抽取一次
    assert len(images) == 2
    assert parsed.stats["images_repeated"] == 2
    assert sorted(round(i.area_ratio, 2) for i in images)[0] < 0.01  # logo


def test_chunks_respect_sections_and_keep_tables_whole():
    blocks = [
        Block("heading", "第一章", 1, level=1),
        Block("text", "甲" * 300 + "。", 1),
        Block("table", "|a|b|\n|---|---|\n|1|2|", 1),
        Block("heading", "1.1 小节", 2, level=2),
        Block("text", "乙" * 100 + "。", 2),
        Block("heading", "第二章", 3, level=1),
        Block("text", "丙。", 3),
    ]
    parents = build_chunks(blocks, parent_chars=1000, child_chars=200, overlap=0)
    assert [p.heading for p in parents] == ["第一章", "第一章 > 1.1 小节", "第二章"]
    first = parents[0]
    assert [c.source_type for c in first.children] == ["text", "text", "table"]
    assert first.children[-1].content.startswith("|a|b|")
    assert parents[1].page_start == 2


def test_split_helpers():
    assert split_text("短句。", 100, 10) == ["短句。"]
    table = "|h1|h2|\n|---|---|\n" + "\n".join(f"|r{i}|v{i}|" for i in range(50))
    parts = split_table(table, 120)
    assert len(parts) > 1
    assert all(p.startswith("|h1|h2|\n|---|---|") for p in parts)


def _make_job(path: Path, kb_id: int | None = None) -> tuple[int, int]:
    with get_sync_sessionmaker()() as s:
        if kb_id is None:
            user = User(username=f"u{path.stem}", hashed_password="x")
            kb = KnowledgeBase(name="kb", owner=user)
            s.add_all([user, kb])
            s.flush()
            kb_id = kb.id
        doc = Document(
            kb_id=kb_id,
            filename=path.name,
            storage_path=str(path),
            file_type="pdf",
            sha256=path.stem.ljust(64, "0"),
        )
        job = IngestJob(document=doc)
        s.add_all([doc, job])
        s.commit()
        return job.id, kb_id


def test_full_ingest_pipeline(tmp_path, fake_llm, memory_qdrant):
    job_id, kb_id = _make_job(make_report_pdf(tmp_path / "a.pdf"))
    with get_sync_sessionmaker()() as s:
        assert run_pipeline(s, job_id, INGEST_STAGES) == JobStatus.succeeded
        job = s.get(IngestJob, job_id)
        doc = job.document
        assert doc.status == DocumentStatus.completed
        assert doc.page_count == 2
        stats = job.stats
        assert stats["images_total"] == 2
        assert stats["images_filtered"] == 1  # logo 被面积阈值过滤
        assert stats["vlm_calls"] == 1
        children = s.scalar(select(func.count()).where(Chunk.document_id == doc.id, Chunk.level == "child"))
        assert doc.chunk_count == children > 0
        image_chunk = s.scalar(select(Chunk).where(Chunk.document_id == doc.id, Chunk.source_type == "image"))
        assert "柱状图" in image_chunk.content
        assert s.get(ImageCaption, s.scalars(select(ImageCaption.sha256)).first()) is not None

    count = memory_qdrant.count(vector_store.collection_name(kb_id)).count
    assert count == children
    assert fake_llm.caption_calls == 1

    # 同一张图在另一份文档里出现：直接复用描述，不再调用 VLM
    job2, _ = _make_job(make_report_pdf(tmp_path / "b.pdf", revenue="1,234"), kb_id=kb_id)
    with get_sync_sessionmaker()() as s:
        assert run_pipeline(s, job2, INGEST_STAGES) == JobStatus.succeeded
        assert s.get(IngestJob, job2).stats["images_cached"] == 1
    assert fake_llm.caption_calls == 1


def test_reingest_replaces_old_chunks_and_vectors(tmp_path, fake_llm, memory_qdrant):
    job_id, kb_id = _make_job(make_report_pdf(tmp_path / "a.pdf"))
    with get_sync_sessionmaker()() as s:
        run_pipeline(s, job_id, INGEST_STAGES)
        doc_id = s.get(IngestJob, job_id).document_id
        first = s.scalar(select(func.count()).where(Chunk.document_id == doc_id))
        job2 = IngestJob(document_id=doc_id, version=2)
        s.add(job2)
        s.commit()
        assert run_pipeline(s, job2.id, INGEST_STAGES) == JobStatus.succeeded
        assert s.scalar(select(func.count()).where(Chunk.document_id == doc_id)) == first
    assert (
        memory_qdrant.count(vector_store.collection_name(kb_id)).count == s.get(Document, doc_id).chunk_count
    )


def test_embedding_failure_rolls_back_chunks(tmp_path, fake_llm, monkeypatch):
    from app.services import llm

    def broken(texts, task="retrieval.passage"):
        raise RuntimeError("embedding 503")

    monkeypatch.setattr(llm, "embed", broken)
    job_id, _ = _make_job(make_report_pdf(tmp_path / "a.pdf"))
    with get_sync_sessionmaker()() as s:
        assert run_pipeline(s, job_id, INGEST_STAGES) == JobStatus.failed
        job = s.get(IngestJob, job_id)
        assert "embedding 503" in job.message
        assert job.stage == "embed"
        assert s.scalar(select(func.count()).where(Chunk.document_id == job.document_id)) == 0


@pytest.mark.parametrize("vlm_enabled", [False])
def test_ingest_without_vlm_still_indexes_text(tmp_path, fake_llm, monkeypatch, vlm_enabled):
    from app.core.config import get_settings

    monkeypatch.setattr(get_settings(), "vlm_enabled", vlm_enabled)
    job_id, _ = _make_job(make_report_pdf(tmp_path / "a.pdf"))
    with get_sync_sessionmaker()() as s:
        assert run_pipeline(s, job_id, INGEST_STAGES) == JobStatus.succeeded
        assert "vlm_skipped" in s.get(IngestJob, job_id).stats
    assert fake_llm.caption_calls == 0


def test_kb_config_overrides_parser_and_vlm(tmp_path, fake_llm):
    job_id, kb_id = _make_job(make_report_pdf(tmp_path / "a.pdf"))
    with get_sync_sessionmaker()() as s:
        s.get(KnowledgeBase, kb_id).config = {"pdf_parser": "fast", "vlm_enabled": False}
        s.commit()
        assert run_pipeline(s, job_id, INGEST_STAGES) == JobStatus.succeeded
        stats = s.get(IngestJob, job_id).stats
    assert stats["pdf_parser"] == "fast"
    assert "docling_unavailable" not in stats  # fast 模式不会尝试 Docling
    assert fake_llm.caption_calls == 0


def test_context_stage_enriches_chunks_and_caches(tmp_path, fake_llm, memory_qdrant, monkeypatch):
    from app.core.config import get_settings

    monkeypatch.setattr(get_settings(), "chunk_context_enabled", True)
    monkeypatch.setattr(get_settings(), "chunk_context_scope", "all")
    seen_texts: list[str] = []
    real_embed = fake_llm.embed
    monkeypatch.setattr(
        "app.services.llm.embed",
        lambda texts, task="retrieval.passage": seen_texts.extend(texts) or real_embed(texts),
    )
    job_id, kb_id = _make_job(make_report_pdf(tmp_path / "ctx.pdf"))
    with get_sync_sessionmaker()() as s:
        assert run_pipeline(s, job_id, INGEST_STAGES) == JobStatus.succeeded
        job = s.get(IngestJob, job_id)
        parents = job.stats["parent_chunks"]
        assert job.stats["context_calls"] == parents == fake_llm.context_calls
        child = s.scalars(
            select(Chunk).where(Chunk.document_id == job.document_id, Chunk.level == "child")
        ).first()
        parent = s.get(Chunk, child.parent_id)
        assert child.context and child.context == parent.context
        assert child.content and child.context not in child.content  # 原文不变
    assert any(child.context in t for t in seen_texts)  # 上下文拼进了向量化文本

    # 同名同内容的文档再入库（如评测重建知识库）：全部命中缓存，不再调用 LLM
    (tmp_path / "again").mkdir()
    with get_sync_sessionmaker()() as s:
        other = KnowledgeBase(name="kb2", owner_id=s.get(KnowledgeBase, kb_id).owner_id)
        s.add(other)
        s.commit()
        other_id = other.id
    job2, _ = _make_job(make_report_pdf(tmp_path / "again" / "ctx.pdf"), kb_id=other_id)
    calls = fake_llm.context_calls
    with get_sync_sessionmaker()() as s:
        assert run_pipeline(s, job2, INGEST_STAGES) == JobStatus.succeeded
        stats = s.get(IngestJob, job2).stats
    assert stats["context_cached"] == parents and stats["context_calls"] == 0
    assert fake_llm.context_calls == calls


def test_context_stage_defaults_to_table_parents(fake_llm, monkeypatch):
    from types import SimpleNamespace

    from app.core.config import get_settings
    from app.worker.stages import context_stage

    monkeypatch.setattr(get_settings(), "chunk_context_enabled", True)
    text_parent, table_parent = Chunk(content="正文段落"), Chunk(content="|项目|金额|")
    text_kid, table_kid = Chunk(source_type="text"), Chunk(source_type="table")
    with get_sync_sessionmaker()() as s:
        ctx = SimpleNamespace(
            session=s,
            stats={},
            document=SimpleNamespace(filename="年报.pdf"),
            job=SimpleNamespace(knowledge_base=None),
            data={"family": [(text_parent, [text_kid]), (table_parent, [table_kid])]},
            report=lambda *a, **k: None,
        )
        monkeypatch.setattr("app.worker.stages.kb_option", lambda ctx, key, default: default)
        context_stage(ctx)
    assert ctx.stats["context_calls"] == 1 == fake_llm.context_calls
    assert table_kid.context and table_parent.context and not text_kid.context
