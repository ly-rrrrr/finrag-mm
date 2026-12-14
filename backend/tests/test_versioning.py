"""切片级增量更新：版本化构建 + 原子切换、按内容指纹复用向量、失败 / 取消 / 过期任务不影响线上版本。"""

import hashlib

import pytest
from sqlalchemy import func, select

from app.db.session import get_sync_sessionmaker
from app.models import Chunk, Document, DocumentStatus, IngestJob, JobStatus
from app.services import llm, tasks_client, vector_store
from app.worker.pipeline import run_pipeline
from app.worker.stages import INGEST_STAGES, write_points
from tests.samples import make_report_pdf
from tests.test_ingest import _make_job


@pytest.fixture
def embedded(monkeypatch, fake_llm) -> list[str]:
    """记录每一条实际送去 embedding 的文本。"""
    texts: list[str] = []
    original = llm.embed

    def counting(batch, task="retrieval.passage"):
        texts.extend(batch)
        return original(batch, task)

    monkeypatch.setattr(llm, "embed", counting)
    return texts


def _ingest_v1(tmp_path) -> tuple[int, int, int]:
    job_id, kb_id = _make_job(make_report_pdf(tmp_path / "年报.pdf"))
    with get_sync_sessionmaker()() as s:
        assert run_pipeline(s, job_id, INGEST_STAGES) == JobStatus.succeeded
        doc = s.get(IngestJob, job_id).document
        assert doc.version == 1
        return doc.id, kb_id, doc.chunk_count


def _new_job(doc_id: int, version: int, source=None) -> int:
    with get_sync_sessionmaker()() as s:
        job = IngestJob(document_id=doc_id, version=version)
        if source is not None:
            data = source.read_bytes()
            job.source_path, job.source_size = str(source), len(data)
            job.source_sha256 = hashlib.sha256(data).hexdigest()
        s.add(job)
        s.commit()
        return job.id


def _points(memory_qdrant, kb_id: int) -> list:
    return memory_qdrant.scroll(vector_store.collection_name(kb_id), limit=1000)[0]


def test_reingest_same_file_reuses_every_vector(tmp_path, embedded, memory_qdrant):
    doc_id, kb_id, children = _ingest_v1(tmp_path)
    first_calls = len(embedded)
    assert first_calls == children

    job2 = _new_job(doc_id, 2)
    with get_sync_sessionmaker()() as s:
        assert run_pipeline(s, job2, INGEST_STAGES) == JobStatus.succeeded
        stats = s.get(IngestJob, job2).stats
        doc = s.get(Document, doc_id)
        assert doc.version == 2 and doc.status == DocumentStatus.completed
        versions = set(s.scalars(select(Chunk.version).where(Chunk.document_id == doc_id)))
    assert len(embedded) == first_calls  # 一条都没有重新向量化
    assert stats["chunks_reused"] == stats["chunks_unchanged"] == children
    assert stats["chunks_embedded"] == stats["chunks_added"] == stats["chunks_removed"] == 0
    assert versions == {2}  # 旧版本切片已删除
    points = _points(memory_qdrant, kb_id)
    assert len(points) == children and {p.payload["version"] for p in points} == {2}


def test_new_version_only_embeds_changed_chunks(tmp_path, embedded, memory_qdrant):
    doc_id, kb_id, children = _ingest_v1(tmp_path)
    old_path = tmp_path / "年报.pdf"
    embedded.clear()

    # 新版本只改了第一节的营业收入（正文和表格），第二节原样保留
    new_file = make_report_pdf(tmp_path / "upload-v2.pdf", revenue="1,234")
    job2 = _new_job(doc_id, 2, source=new_file)
    with get_sync_sessionmaker()() as s:
        assert run_pipeline(s, job2, INGEST_STAGES) == JobStatus.succeeded
        stats = s.get(IngestJob, job2).stats
        doc = s.get(Document, doc_id)
        contents = list(s.scalars(select(Chunk.content).where(Chunk.document_id == doc_id)))
        assert doc.storage_path == str(new_file)
        assert doc.sha256 == hashlib.sha256(new_file.read_bytes()).hexdigest()
        assert doc.filename == "年报.pdf"  # 文档身份不变
    assert 0 < stats["chunks_embedded"] == len(embedded) < stats["child_chunks"]
    assert stats["chunks_unchanged"] > 0 and stats["chunks_removed"] > 0
    assert all("1,234" in t for t in embedded if "营业收入" in t and "3,375" not in t)
    # （假 VLM 的图片描述里固定有 3,375，所以按正文句子判断）
    assert any("人民币1,234亿元" in c for c in contents) and not any("人民币3,375亿元" in c for c in contents)
    assert not old_path.exists()  # 切换成功后删除旧文件
    points = _points(memory_qdrant, kb_id)
    assert len(points) == stats["child_chunks"] and {p.payload["version"] for p in points} == {2}


def test_failed_update_keeps_live_version(tmp_path, fake_llm, memory_qdrant, monkeypatch):
    doc_id, kb_id, children = _ingest_v1(tmp_path)
    new_file = make_report_pdf(tmp_path / "upload-v2.pdf", revenue="1,234")

    def broken(texts, task="retrieval.passage"):
        raise RuntimeError("embedding 503")

    monkeypatch.setattr(llm, "embed", broken)
    job2 = _new_job(doc_id, 2, source=new_file)
    with get_sync_sessionmaker()() as s:
        assert run_pipeline(s, job2, INGEST_STAGES) == JobStatus.failed
        job = s.get(IngestJob, job2)
        doc = s.get(Document, doc_id)
        assert "继续使用第 1 版" in job.message
        assert doc.version == 1 and doc.status == DocumentStatus.completed
        assert doc.chunk_count == children
        assert set(s.scalars(select(Chunk.version).where(Chunk.document_id == doc_id))) == {1}
        assert (
            s.scalar(select(func.count()).where(Chunk.document_id == doc_id, Chunk.level == "child"))
            == children
        )
    assert not new_file.exists()  # 没切换成功的新文件被清理
    assert (tmp_path / "年报.pdf").exists()
    assert {p.payload["version"] for p in _points(memory_qdrant, kb_id)} == {1}


def test_cancelled_update_keeps_live_version(tmp_path, fake_llm, memory_qdrant):
    doc_id, kb_id, children = _ingest_v1(tmp_path)
    job2 = _new_job(doc_id, 2)

    def cancel_then_write(ctx):
        ctx.session.commit()
        with get_sync_sessionmaker()() as other:  # API 在另一个会话里点了取消
            other.get(IngestJob, job2).cancel_requested = True
            other.commit()
        write_points(ctx)  # 新版本的点已写入，随后的进度上报发现取消

    stages = [*INGEST_STAGES[:-1], ("index", 0.1, cancel_then_write)]
    with get_sync_sessionmaker()() as s:
        assert run_pipeline(s, job2, stages) == JobStatus.cancelled
        doc = s.get(Document, doc_id)
        assert doc.version == 1 and doc.status == DocumentStatus.completed
        assert set(s.scalars(select(Chunk.version).where(Chunk.document_id == doc_id))) == {1}
    points = _points(memory_qdrant, kb_id)
    assert len(points) == children and {p.payload["version"] for p in points} == {1}


def test_stale_job_is_discarded(tmp_path, fake_llm):
    doc_id, _, children = _ingest_v1(tmp_path)
    stale = _new_job(doc_id, 1)  # 例如旧消息被重复投递：版本号不比线上新
    with get_sync_sessionmaker()() as s:
        status = run_pipeline(s, stale, [("x", 1.0, lambda ctx: pytest.fail("should not run"))])
        assert status == JobStatus.cancelled
        assert "过期" in s.get(IngestJob, stale).message
        doc = s.get(Document, doc_id)
        assert doc.version == 1 and doc.status == DocumentStatus.completed and doc.chunk_count == children


def test_interrupted_after_switch_is_marked_succeeded(tmp_path, fake_llm, memory_qdrant):
    from app.worker.pipeline import recover_interrupted_jobs

    doc_id, kb_id, children = _ingest_v1(tmp_path)
    with get_sync_sessionmaker()() as s:
        job = s.scalar(select(IngestJob).where(IngestJob.document_id == doc_id))
        job.status = JobStatus.running  # 切换已提交，但 Worker 在标记完成前重启
        s.commit()
        assert recover_interrupted_jobs(s) == 1
        assert job.status == JobStatus.succeeded
        assert (
            s.scalar(select(func.count()).where(Chunk.document_id == doc_id, Chunk.level == "child"))
            == children
        )
    assert len(_points(memory_qdrant, kb_id)) == children


@pytest.fixture
def deferred(monkeypatch) -> list[int]:
    jobs: list[int] = []

    def fake_enqueue(job_id: int) -> str:
        jobs.append(job_id)
        return f"task-{job_id}"

    monkeypatch.setattr(tasks_client, "enqueue_ingest", fake_enqueue)
    return jobs


async def test_search_uses_live_version_until_switch(auth_client, fake_llm, deferred, tmp_path):
    kb_id = (await auth_client.post("/api/knowledge-bases", json={"name": "年报"})).json()["id"]
    url = f"/api/knowledge-bases/{kb_id}/documents"
    v1 = make_report_pdf(tmp_path / "v1.pdf").read_bytes()
    doc = (await auth_client.post(url, files={"file": ("年报.pdf", v1)})).json()
    with get_sync_sessionmaker()() as s:
        run_pipeline(s, deferred[-1], INGEST_STAGES)

    # 同名上传 = 新版本；内容没变则拒绝
    assert (await auth_client.post(url, files={"file": ("年报.pdf", v1)})).status_code == 409
    v2 = make_report_pdf(tmp_path / "v2.pdf", revenue="1,234").read_bytes()
    resp = await auth_client.post(f"/api/documents/{doc['id']}/versions", files={"file": ("新版.pdf", v2)})
    assert resp.status_code == 202
    body = resp.json()
    assert body["id"] == doc["id"] and body["version"] == 1 and body["latest_job"]["version"] == 2
    # 进行中再传一次：409
    again = await auth_client.post(
        f"/api/documents/{doc['id']}/versions", files={"file": ("x.pdf", v2 + b" ")}
    )
    assert again.status_code == 409

    # 新版本的切片和向量都写好了，但还没切换：检索、切片列表仍然只看第 1 版
    stages = [*INGEST_STAGES[:-1], ("index", 0.1, write_points)]
    with get_sync_sessionmaker()() as s:
        run_pipeline(s, deferred[-1], stages)
        assert s.get(Document, doc["id"]).version == 1
    search = f"/api/knowledge-bases/{kb_id}/search"
    hits = (await auth_client.post(search, json={"query": "营业收入"})).json()["hits"]
    assert hits and all(h["document_id"] == doc["id"] for h in hits)
    assert any("3,375" in h["content"] for h in hits) and not any("1,234" in h["content"] for h in hits)
    chunks = (await auth_client.get(f"/api/documents/{doc['id']}/chunks")).json()
    assert not any("1,234" in c["content"] for c in chunks["items"])

    # 再传一个新版本（第 3 版）并完整跑完：切换后只剩第 3 版
    resp = await auth_client.post(url, files={"file": ("年报.pdf", v2)})
    assert resp.status_code == 201 and resp.json()["latest_job"]["version"] == 3
    with get_sync_sessionmaker()() as s:
        assert run_pipeline(s, deferred[-1], INGEST_STAGES) == JobStatus.succeeded
    hits = (await auth_client.post(search, json={"query": "营业收入"})).json()["hits"]
    assert any("1,234" in h["content"] for h in hits) and not any("3,375" in h["content"] for h in hits)
    detail = (await auth_client.get(f"/api/documents/{doc['id']}")).json()
    assert detail["version"] == 3 and detail["status"] == "completed"
    with get_sync_sessionmaker()() as s:
        assert set(s.scalars(select(Chunk.version).where(Chunk.document_id == doc["id"]))) == {3}


async def test_new_version_must_keep_file_type(auth_client, fake_llm, deferred, tmp_path):
    kb_id = (await auth_client.post("/api/knowledge-bases", json={"name": "kb"})).json()["id"]
    doc = (
        await auth_client.post(
            f"/api/knowledge-bases/{kb_id}/documents",
            files={"file": ("a.pdf", make_report_pdf(tmp_path / "a.pdf").read_bytes())},
        )
    ).json()
    resp = await auth_client.post(f"/api/documents/{doc['id']}/versions", files={"file": ("a.txt", b"hello")})
    assert resp.status_code == 415
