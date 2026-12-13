import redis.asyncio as aioredis
from fastapi import APIRouter, Response
from fastapi.concurrency import run_in_threadpool
from sqlalchemy import text

from app.api.deps import DB
from app.core.config import get_settings
from app.services import vector_store

router = APIRouter(tags=["health"])


@router.get("/health")
async def health(db: DB, response: Response) -> dict:
    """依赖健康检查：数据库、Redis、Qdrant。任一不可用返回 503，方便 Compose / K8s 探活。"""
    checks: dict[str, bool] = {}
    try:
        await db.execute(text("SELECT 1"))
        checks["database"] = True
    except Exception:  # noqa: BLE001
        checks["database"] = False

    client = aioredis.from_url(get_settings().redis_url, socket_connect_timeout=2)
    try:
        checks["redis"] = bool(await client.ping())
    except Exception:  # noqa: BLE001
        checks["redis"] = False
    finally:
        await client.aclose()

    checks["qdrant"] = await run_in_threadpool(vector_store.healthy)

    ok = all(checks.values())
    if not ok:
        response.status_code = 503
    return {"status": "ok" if ok else "degraded", "checks": checks}
