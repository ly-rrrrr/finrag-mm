from celery import Celery

from app.core.config import get_settings

settings = get_settings()

celery_app = Celery(
    "finrag", broker=settings.redis_url, backend=settings.redis_url, include=["app.worker.tasks"]
)
celery_app.conf.update(
    task_acks_late=True,  # Worker 崩溃时任务重新投递
    worker_prefetch_multiplier=1,  # 入库是重任务，一次只取一个
    task_track_started=True,
    task_always_eager=settings.celery_task_always_eager,
    broker_connection_retry_on_startup=True,
)
