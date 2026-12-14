from celery.signals import worker_ready
from loguru import logger

from app.db.session import get_sync_sessionmaker
from app.worker.celery_app import celery_app
from app.worker.pipeline import recover_interrupted_jobs, run_pipeline
from app.worker.stages import INGEST_STAGES


@celery_app.task(name="ingest_document")
def ingest_document(job_id: int) -> str:
    with get_sync_sessionmaker()() as session:
        return run_pipeline(session, job_id, INGEST_STAGES).value


@worker_ready.connect
def _recover_on_start(**_kwargs) -> None:
    """只有一个 Worker 服务：它启动时，数据库里还是"入库中"的任务一定是上次被打断的。"""
    try:
        with get_sync_sessionmaker()() as session:
            recover_interrupted_jobs(session)
    except Exception as exc:  # noqa: BLE001 - 恢复失败不影响 Worker 启动
        logger.warning(f"恢复中断任务失败: {exc}")
