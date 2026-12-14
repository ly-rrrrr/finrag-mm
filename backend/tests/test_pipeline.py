import pytest

from app.db.session import get_sync_sessionmaker
from app.models import Document, DocumentStatus, IngestJob, JobStatus, KnowledgeBase, User
from app.worker.pipeline import IngestContext, run_pipeline


@pytest.fixture
def job_id(tmp_path) -> int:
    f = tmp_path / "a.txt"
    f.write_text("hello")
    with get_sync_sessionmaker()() as s:
        user = User(username="u", hashed_password="x")
        kb = KnowledgeBase(name="kb", owner=user)
        doc = Document(
            knowledge_base=kb, filename="a.txt", storage_path=str(f), file_type="txt", sha256="0" * 64
        )
        job = IngestJob(document=doc)
        s.add_all([user, kb, doc, job])
        s.commit()
        return job.id


def _load(job_id: int) -> tuple[IngestJob, Document]:
    with get_sync_sessionmaker()() as s:
        job = s.get(IngestJob, job_id)
        return job, job.document


def test_progress_is_weighted_across_stages(job_id):
    seen: list[float] = []

    def stage_a(ctx: IngestContext):
        ctx.report(0.5)
        seen.append(ctx.job.progress)

    def stage_b(ctx: IngestContext):
        ctx.report(0.5)
        seen.append(ctx.job.progress)

    with get_sync_sessionmaker()() as s:
        status = run_pipeline(s, job_id, [("a", 1.0, stage_a), ("b", 3.0, stage_b)])
    assert status == JobStatus.succeeded
    assert seen == [0.125, 0.625]
    job, doc = _load(job_id)
    assert job.progress == 1.0
    assert set(job.stats) == {"a_sec", "b_sec"}
    assert doc.status == DocumentStatus.completed


def test_cancel_during_stage_stops_and_cleans_vectors(job_id, fake_vector_store):
    ran_after_cancel = []

    def slow_stage(ctx: IngestContext):
        for i in range(10):
            if i == 3:
                # 另一个会话（API）设置取消标记
                with get_sync_sessionmaker()() as other:
                    other.get(IngestJob, job_id).cancel_requested = True
                    other.commit()
            ctx.report(i / 10)

    with get_sync_sessionmaker()() as s:
        status = run_pipeline(s, job_id, [("slow", 1.0, slow_stage), ("never", 1.0, ran_after_cancel.append)])
    assert status == JobStatus.cancelled
    assert ran_after_cancel == []
    job, doc = _load(job_id)
    assert job.finished_at is not None
    assert doc.status == DocumentStatus.cancelled
    assert ("delete_version", doc.kb_id, doc.id, job.version) in fake_vector_store


def test_failure_is_recorded(job_id, fake_vector_store):
    def boom(ctx: IngestContext):
        raise RuntimeError("parser crashed")

    with get_sync_sessionmaker()() as s:
        status = run_pipeline(s, job_id, [("parse", 1.0, boom)])
    assert status == JobStatus.failed
    job, doc = _load(job_id)
    assert "parser crashed" in job.message
    assert doc.status == DocumentStatus.failed
    assert fake_vector_store  # 失败时也会清理


def test_cancelled_before_start(job_id):
    with get_sync_sessionmaker()() as s:
        s.get(IngestJob, job_id).cancel_requested = True
        s.commit()
        status = run_pipeline(s, job_id, [("x", 1.0, lambda ctx: pytest.fail("should not run"))])
    assert status == JobStatus.cancelled


def test_missing_file_fails(job_id, tmp_path):
    (tmp_path / "a.txt").unlink()
    with get_sync_sessionmaker()() as s:
        assert run_pipeline(s, job_id) == JobStatus.failed


def test_redelivered_task_is_skipped(job_id):
    with get_sync_sessionmaker()() as s:
        assert run_pipeline(s, job_id, [("a", 1.0, lambda ctx: None)]) == JobStatus.succeeded
        # Worker 重启后 Redis 重新投递同一条消息：不能再跑一遍
        status = run_pipeline(s, job_id, [("a", 1.0, lambda ctx: pytest.fail("should not rerun"))])
    assert status == JobStatus.succeeded


def test_recover_interrupted_jobs(job_id, tmp_path, fake_vector_store):
    from app.worker.pipeline import recover_interrupted_jobs

    with get_sync_sessionmaker()() as s:
        job = s.get(IngestJob, job_id)
        job.status = JobStatus.running  # 模拟 Worker 跑到一半被重启
        doc2 = Document(
            kb_id=job.document.kb_id,
            filename="b.txt",
            storage_path=str(tmp_path / "b.txt"),
            file_type="txt",
            sha256="1" * 64,
        )
        cancelling = IngestJob(document=doc2, status=JobStatus.running, cancel_requested=True)
        queued_doc = Document(
            kb_id=job.document.kb_id,
            filename="c.txt",
            storage_path=str(tmp_path / "c.txt"),
            file_type="txt",
            sha256="2" * 64,
        )
        queued = IngestJob(document=queued_doc)
        s.add_all([doc2, cancelling, queued_doc, queued])
        s.commit()
        assert recover_interrupted_jobs(s) == 2
        assert s.get(IngestJob, job_id).status == JobStatus.failed
        assert "重新入库" in s.get(IngestJob, job_id).message
        assert cancelling.status == JobStatus.cancelled
        assert queued.status == JobStatus.queued  # 排队中的不动
        assert s.get(IngestJob, job_id).document.status == DocumentStatus.failed
