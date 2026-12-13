from app.db.session import get_sync_sessionmaker
from app.worker.celery_app import celery_app
from app.worker.pipeline import run_pipeline
from app.worker.stages import INGEST_STAGES


@celery_app.task(name="ingest_document")
def ingest_document(job_id: int) -> str:
    with get_sync_sessionmaker()() as session:
        return run_pipeline(session, job_id, INGEST_STAGES).value
