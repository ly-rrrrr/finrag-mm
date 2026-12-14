"""入库流水线框架：阶段化执行、进度上报、协作式取消。

每个阶段是一个函数 ``stage(ctx)``。阶段内部在循环里调用 ``ctx.report()`` 上报进度，
``report`` 同时检查取消标记：用户点了“取消”后，下一次 ``report`` 会抛出 ``JobCancelled``，
流水线据此清理已写入的向量并把任务标记为 cancelled。

具体的入库阶段（解析 / 图片描述 / 切块 / 向量化 / 写索引）定义在 ``app.worker.stages``。
"""

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from loguru import logger
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.models import Chunk, Document, DocumentStatus, IngestJob, JobStatus, utcnow
from app.services import vector_store


class JobCancelled(Exception):
    pass


@dataclass
class IngestContext:
    session: Session
    job: IngestJob
    document: Document
    stats: dict = field(default_factory=dict)
    data: dict = field(default_factory=dict)  # 阶段之间传递的中间结果（解析结果、子块、向量等）
    # 阶段在总进度中的区间 [start, end)
    _span: tuple[float, float] = (0.0, 1.0)

    def check_cancelled(self) -> None:
        self.session.refresh(self.job, attribute_names=["cancel_requested"])
        if self.job.cancel_requested:
            raise JobCancelled()

    def report(self, fraction: float, message: str | None = None) -> None:
        """上报当前阶段内的进度（0~1），并检查是否被取消。"""
        start, end = self._span
        self.job.progress = round(start + (end - start) * max(0.0, min(1.0, fraction)), 4)
        if message is not None:
            self.job.message = message
        self.session.commit()
        self.check_cancelled()


Stage = tuple[str, float, Callable[[IngestContext], None]]  # (名称, 权重, 函数)


def validate_file(ctx: IngestContext) -> None:
    path = Path(ctx.document.storage_path)
    if not path.exists():
        raise FileNotFoundError(f"文件不存在: {path}")
    ctx.report(1.0, "文件校验通过")


DEFAULT_STAGES: list[Stage] = [
    ("validate", 1.0, validate_file),
]


def run_pipeline(session: Session, job_id: int, stages: list[Stage] | None = None) -> JobStatus:
    stages = stages or DEFAULT_STAGES
    job = session.get(IngestJob, job_id)
    if job is None:
        raise ValueError(f"任务不存在: {job_id}")
    document = job.document
    if job.status.is_finished:
        # 消息被重复投递（acks_late：Worker 重启后 Redis 会把没确认的任务再发一次），任务已经有结果了
        logger.info(f"[job {job_id}] 已是 {job.status.value} 状态，跳过重复投递")
        return job.status
    if job.cancel_requested:
        _finish(session, job, document, JobStatus.cancelled, "任务在开始前已取消")
        return job.status

    job.status = JobStatus.running
    job.started_at = utcnow()
    document.status = DocumentStatus.processing
    session.commit()

    logger.info(f"[job {job_id}] 开始入库《{document.filename}》（{document.file_size / 1024:.0f} KB）")
    ctx = IngestContext(session=session, job=job, document=document)
    total = sum(weight for _, weight, _ in stages) or 1.0
    done = 0.0
    try:
        for name, weight, fn in stages:
            ctx._span = (done / total, (done + weight) / total)
            job.stage = name
            session.commit()
            ctx.check_cancelled()
            t0 = time.perf_counter()
            fn(ctx)
            ctx.stats[f"{name}_sec"] = round(time.perf_counter() - t0, 3)
            logger.info(f"[job {job_id}] {name} 完成，耗时 {ctx.stats[f'{name}_sec']}s：{job.message or ''}")
            done += weight
        job.stats = ctx.stats
        _finish(session, job, document, JobStatus.succeeded, "入库完成")
        total = sum(v for k, v in ctx.stats.items() if k.endswith("_sec"))
        logger.info(
            f"[job {job_id}] 入库完成《{document.filename}》，共 {document.chunk_count} 个子块，总耗时 {total:.1f}s"
        )
    except JobCancelled:
        session.rollback()
        _cleanup(session, document)
        job.stats = ctx.stats
        _finish(session, job, document, JobStatus.cancelled, "已取消")
        logger.info(f"[job {job_id}] 已取消（停在 {job.stage} 阶段），已清理写入的数据")
    except Exception as exc:  # noqa: BLE001 - 任何失败都要落库，方便前端展示
        logger.exception(f"入库失败 job={job_id}")
        session.rollback()
        _cleanup(session, document)
        job.stats = ctx.stats
        _finish(session, job, document, JobStatus.failed, f"{type(exc).__name__}: {exc}"[:2000])
    return job.status


def _cleanup(session: Session, document: Document) -> None:
    """失败或取消时删除本次写入的切块和向量，文档不会处于"一半入库"的状态。"""
    session.execute(delete(Chunk).where(Chunk.document_id == document.id))
    document.chunk_count = 0
    try:
        vector_store.delete_document(document.kb_id, document.id)
    except Exception as exc:  # noqa: BLE001 - 清理失败不影响任务状态落库
        logger.warning(f"清理向量失败 doc={document.id}: {exc}")


def _finish(session: Session, job: IngestJob, document: Document, status: JobStatus, message: str) -> None:
    job.status = status
    job.message = message
    job.finished_at = utcnow()
    if status == JobStatus.succeeded:
        job.progress = 1.0
    document.status = {
        JobStatus.succeeded: DocumentStatus.completed,
        JobStatus.failed: DocumentStatus.failed,
        JobStatus.cancelled: DocumentStatus.cancelled,
    }[status]
    session.commit()


def recover_interrupted_jobs(session: Session) -> int:
    """Worker 启动时调用：上次 Worker 退出（重启、重新构建、崩溃）时正在跑的任务不会再有人处理，
    状态会一直停在"入库中"、点取消也只会停在"正在取消…"。这里把它们结束掉：
    已请求取消的标记为已取消，其余标记为失败并提示重新入库；同时清掉写了一半的切块和向量。
    排队中的任务不动——它们还在 Redis 队列里，会被正常执行。
    """
    jobs = session.scalars(select(IngestJob).where(IngestJob.status == JobStatus.running)).all()
    for job in jobs:
        document = job.document
        _cleanup(session, document)
        if job.cancel_requested:
            _finish(session, job, document, JobStatus.cancelled, "已取消")
        else:
            _finish(session, job, document, JobStatus.failed, "入库被中断（服务重启），请点「重新入库」")
    if jobs:
        logger.warning(f"Worker 启动：结束了 {len(jobs)} 个被中断的入库任务")
    return len(jobs)
