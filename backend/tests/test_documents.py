from app.db.session import get_sync_sessionmaker
from app.models import Document
from app.services import tasks_client
from app.worker.pipeline import run_pipeline


async def _create_kb(c) -> int:
    return (await c.post("/api/knowledge-bases", json={"name": "kb"})).json()["id"]


async def _upload(c, kb_id: int, name: str = "a.pdf", content: bytes = b"%PDF-1.4 demo"):
    return await c.post(f"/api/knowledge-bases/{kb_id}/documents", files={"file": (name, content)})


async def test_upload_creates_document_and_queues_job(auth_client, enqueued):
    kb_id = await _create_kb(auth_client)
    resp = await _upload(auth_client, kb_id)
    assert resp.status_code == 201
    doc = resp.json()
    assert doc["filename"] == "a.pdf"
    assert doc["status"] == "pending"
    assert doc["latest_job"]["status"] == "queued"
    assert enqueued["jobs"] == [doc["latest_job"]["id"]]

    kb = (await auth_client.get(f"/api/knowledge-bases/{kb_id}")).json()
    assert kb["document_count"] == 1


async def test_upload_rejects_unsupported_type(auth_client, enqueued):
    kb_id = await _create_kb(auth_client)
    resp = await _upload(auth_client, kb_id, name="evil.exe")
    assert resp.status_code == 415
    assert enqueued["jobs"] == []


async def test_upload_dedupes_by_content(auth_client, enqueued):
    kb_id = await _create_kb(auth_client)
    assert (await _upload(auth_client, kb_id, "a.pdf", b"same")).status_code == 201
    dup = await _upload(auth_client, kb_id, "renamed.pdf", b"same")
    assert dup.status_code == 409
    assert "a.pdf" in dup.json()["detail"]


async def test_cancel_queued_job_revokes_task(auth_client, enqueued):
    kb_id = await _create_kb(auth_client)
    job = (await _upload(auth_client, kb_id)).json()["latest_job"]

    resp = await auth_client.post(f"/api/jobs/{job['id']}/cancel")
    assert resp.status_code == 200
    assert resp.json()["status"] == "cancelled"
    assert enqueued["revoked"] == [f"task-{job['id']}"]

    doc = (await auth_client.get(f"/api/documents/{job['document_id']}")).json()
    assert doc["status"] == "cancelled"
    # 已结束的任务不能再取消
    assert (await auth_client.post(f"/api/jobs/{job['id']}/cancel")).status_code == 409


async def test_reingest_after_cancel_and_delete(auth_client, enqueued, fake_vector_store):
    kb_id = await _create_kb(auth_client)
    doc = (await _upload(auth_client, kb_id)).json()
    await auth_client.post(f"/api/jobs/{doc['latest_job']['id']}/cancel")

    again = await auth_client.post(f"/api/documents/{doc['id']}/reingest")
    assert again.status_code == 200
    assert again.json()["latest_job"]["status"] == "queued"
    assert again.json()["latest_job"]["id"] != doc["latest_job"]["id"]

    # 有进行中任务时不允许删除或再次重建
    assert (await auth_client.post(f"/api/documents/{doc['id']}/reingest")).status_code == 409
    assert (await auth_client.delete(f"/api/documents/{doc['id']}")).status_code == 409

    await auth_client.post(f"/api/jobs/{again.json()['latest_job']['id']}/cancel")
    assert (await auth_client.delete(f"/api/documents/{doc['id']}")).status_code == 204
    assert ("delete_document", kb_id, doc["id"]) in fake_vector_store


async def test_enqueue_failure_marks_job_failed(auth_client, monkeypatch):
    def broken(job_id: int) -> str:
        raise ConnectionError("redis down")

    monkeypatch.setattr(tasks_client, "enqueue_ingest", broken)
    kb_id = await _create_kb(auth_client)
    doc = (await _upload(auth_client, kb_id)).json()
    assert doc["status"] == "failed"
    assert doc["latest_job"]["status"] == "failed"
    assert "redis down" in doc["latest_job"]["message"]


async def test_upload_then_worker_runs_pipeline(auth_client, monkeypatch):
    """模拟 Worker：投递时直接用同步会话执行流水线，验证上传 → 入库 → 状态回写的完整链路。"""

    def run_inline(job_id: int) -> str:
        with get_sync_sessionmaker()() as s:
            run_pipeline(s, job_id)
        return "inline"

    monkeypatch.setattr(tasks_client, "enqueue_ingest", run_inline)
    kb_id = await _create_kb(auth_client)
    doc = (await _upload(auth_client, kb_id)).json()
    assert doc["status"] == "completed"
    job = doc["latest_job"]
    assert job["status"] == "succeeded"
    assert job["progress"] == 1.0
    assert "validate_sec" in job["stats"]


async def test_download_source_file(auth_client, enqueued):
    kb_id = await _create_kb(auth_client)
    doc = (await _upload(auth_client, kb_id, "报告.pdf", b"%PDF-1.4 source")).json()
    resp = await auth_client.get(f"/api/documents/{doc['id']}/file")
    assert resp.status_code == 200
    assert resp.content == b"%PDF-1.4 source"
    assert resp.headers["content-type"] == "application/pdf"
    assert resp.headers["content-disposition"].startswith("inline")


async def test_list_chunks_filters_and_parent(auth_client, enqueued):
    from app.models import Chunk

    kb_id = await _create_kb(auth_client)
    doc = (await _upload(auth_client, kb_id)).json()
    with get_sync_sessionmaker()() as s:
        s.get(Document, doc["id"]).version = 1  # 切片属于第 1 版（线上版本）
        parent = Chunk(
            document_id=doc["id"], level="parent", heading="第一节", content="父块全文", page_start=1
        )
        s.add(parent)
        s.flush()
        for i, kind in enumerate(["text", "table", "text", "image"]):
            s.add(
                Chunk(
                    document_id=doc["id"],
                    parent_id=parent.id,
                    level="child",
                    source_type=kind,
                    heading="第一节",
                    content=f"内容{i} 营业收入" if i == 2 else f"内容{i}",
                    page_start=1,
                )
            )
        s.commit()
        parent_id = parent.id
    data = (await auth_client.get(f"/api/documents/{doc['id']}/chunks")).json()
    assert data["total"] == 4 and data["counts"] == {"text": 2, "table": 1, "image": 1}
    assert [c["content"] for c in data["items"]][0] == "内容0"
    tables = (
        await auth_client.get(f"/api/documents/{doc['id']}/chunks", params={"source_type": "table"})
    ).json()
    assert tables["total"] == 1 and tables["items"][0]["source_type"] == "table"
    found = (await auth_client.get(f"/api/documents/{doc['id']}/chunks", params={"q": "营业收入"})).json()
    assert found["total"] == 1
    paged = (
        await auth_client.get(f"/api/documents/{doc['id']}/chunks", params={"size": 3, "page": 2})
    ).json()
    assert len(paged["items"]) == 1
    parent = (await auth_client.get(f"/api/chunks/{parent_id}")).json()
    assert parent["content"] == "父块全文" and parent["level"] == "parent"
