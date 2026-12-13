"""API 侧与 Celery 交互的薄封装，测试中可以整体替换。"""

from loguru import logger


def enqueue_ingest(job_id: int) -> str:
    from app.worker.tasks import ingest_document

    return ingest_document.delay(job_id).id


def revoke(task_id: str | None) -> None:
    """撤销尚未开始的任务。已在运行的任务靠 cancel_requested 协作式退出，不强杀进程，
    这样流水线有机会清理已写入的向量。"""
    if not task_id:
        return
    from app.worker.celery_app import celery_app

    try:
        celery_app.control.revoke(task_id)
    except Exception as exc:  # noqa: BLE001 - broker 不可用时不影响取消标记落库
        logger.warning(f"撤销 Celery 任务失败 {task_id}: {exc}")
