"""测试使用 SQLite（API 用 aiosqlite，流水线用同步驱动），不依赖 PostgreSQL / Redis / Qdrant。"""

import os
import tempfile
from pathlib import Path

_TMP = Path(tempfile.mkdtemp(prefix="finrag-test-"))
os.environ.update(
    ENV="test",
    DATABASE_URL=f"sqlite+aiosqlite:///{_TMP / 'test.db'}",
    DATABASE_URL_SYNC=f"sqlite:///{_TMP / 'test.db'}",
    UPLOAD_DIR=str(_TMP / "uploads"),
    JWT_SECRET="test-secret-0123456789abcdef0123456789",
    ADMIN_USERNAME="admin",
    ADMIN_PASSWORD="admin-pass",
    REDIS_URL="redis://127.0.0.1:1/0",
    LLM_API_KEY="test-key",
    EMBEDDING_DIM="64",
    CHUNK_CONTEXT_ENABLED="false",  # 需要上下文增强的用例用 FakeLLM 并自己打开
    PDF_PARSER="auto",  # 测试环境没有 MinerU 服务；需要 MinerU 的用例自己指定
)

import httpx  # noqa: E402
import pytest  # noqa: E402

from app.db.session import get_async_engine, get_sync_sessionmaker  # noqa: E402
from app.main import app, ensure_admin  # noqa: E402
from app.models import Base  # noqa: E402
from app.services import tasks_client, vector_store  # noqa: E402


@pytest.fixture(autouse=True)
def _db():
    engine = get_sync_sessionmaker().kw["bind"]
    Base.metadata.create_all(engine)
    yield
    Base.metadata.drop_all(engine)


@pytest.fixture(autouse=True)
def memory_qdrant(monkeypatch):
    """每个测试一个进程内的 Qdrant（local mode），支持稀疏向量与 RRF 融合，行为与服务端一致。"""
    from qdrant_client import QdrantClient

    client = QdrantClient(":memory:")
    monkeypatch.setattr(vector_store, "get_client", lambda: client)
    return client


@pytest.fixture
def fake_vector_store(monkeypatch):
    """只记录调用、不真正操作向量库，用于断言删除逻辑。"""
    calls: list[tuple] = []
    monkeypatch.setattr(
        vector_store,
        "delete_document",
        lambda kb_id, doc_id, client=None: calls.append(("delete_document", kb_id, doc_id)),
    )
    monkeypatch.setattr(
        vector_store,
        "delete_version",
        lambda kb_id, doc_id, version, client=None: calls.append(("delete_version", kb_id, doc_id, version)),
    )
    monkeypatch.setattr(
        vector_store, "drop_collection", lambda kb_id, client=None: calls.append(("drop_collection", kb_id))
    )
    return calls


@pytest.fixture
def enqueued(monkeypatch):
    """替换 Celery 投递：只记录 job_id，不真正执行。"""
    jobs: list[int] = []
    revoked: list[str] = []

    def fake_enqueue(job_id: int) -> str:
        jobs.append(job_id)
        return f"task-{job_id}"

    monkeypatch.setattr(tasks_client, "enqueue_ingest", fake_enqueue)
    monkeypatch.setattr(tasks_client, "revoke", lambda task_id: revoked.append(task_id))
    return {"jobs": jobs, "revoked": revoked}


@pytest.fixture
async def client():
    await ensure_admin()
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c
    await get_async_engine().dispose()


@pytest.fixture
async def auth_client(client):
    resp = await client.post("/api/auth/login", data={"username": "admin", "password": "admin-pass"})
    client.headers["Authorization"] = f"Bearer {resp.json()['access_token']}"
    return client


@pytest.fixture
def fake_llm(monkeypatch):
    from tests.fakes import FakeLLM

    fake = FakeLLM()
    fake.install(monkeypatch)
    return fake
