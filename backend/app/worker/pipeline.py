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


class StaleVersion(Exception):
    """文档已经切换到比本任务更新的版本（例如旧任务被重复投递），本任务的结果作废。"""


@dataclass
class IngestContext:
    session: Session
    job: IngestJob
    document: Document
    stats: dict = field(default_factory=dict)
    data: dict = field(default_factory=dict)  # 阶段之间传递的中间结果（解析结果、子块、向量等）
    # 阶段在总进度中的区间 [start, end)
    _span: tuple[float, float] = (0.0, 1.0)

    @property
    def source_path(self) -> Path:
        """本次要入库的文件：上传了新版本时是新文件，否则是文档当前的文件。"""
        return Path(self.job.source_path or self.document.storage_path)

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
    path = ctx.source_path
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
    if document.version >= job.version:
        _finish(
            session, job, document, JobStatus.cancelled, f"文档已是第 {document.version} 版，本任务已过期"
        )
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
        _finish(session, job, document, JobStatus.succeeded, f"入库完成（第 {document.version} 版）")
        total = sum(v for k, v in ctx.stats.items() if k.endswith("_sec"))
        logger.info(
            f"[job {job_id}] 入库完成《{document.filename}》，共 {document.chunk_count} 个子块，总耗时 {total:.1f}s"
        )
    except StaleVersion as exc:
        session.rollback()
        _cleanup(session, document, job)
        job.stats = ctx.stats
        _finish(session, job, document, JobStatus.cancelled, str(exc))
    except JobCancelled:
        session.rollback()
        _cleanup(session, document, job)
        job.stats = ctx.stats
        _finish(session, job, document, JobStatus.cancelled, "已取消" + _keep_note(document))
        logger.info(f"[job {job_id}] 已取消（停在 {job.stage} 阶段），已清理写入的数据")
    except Exception as exc:  # noqa: BLE001 - 任何失败都要落库，方便前端展示
        logger.exception(f"入库失败 job={job_id}")
        session.rollback()
        _cleanup(session, document, job)
        job.stats = ctx.stats
        _finish(
            session,
            job,
            document,
            JobStatus.failed,
            f"{type(exc).__name__}: {exc}"[:1900] + _keep_note(document),
        )
    return job.status


def _keep_note(document: Document) -> str:
    return f"（继续使用第 {document.version} 版）" if document.version else ""


def _cleanup(session: Session, document: Document, job: IngestJob) -> None:
    """失败或取消时只删除本任务正在构建的那一版切块和向量；线上版本不受影响，文档不会处于"一半入库"的状态。"""
    if document.version == job.version:
        return  # 已经切换成功（切换之后才中断），这一版就是线上版本，不能删
    session.execute(delete(Chunk).where(Chunk.document_id == document.id, Chunk.version == job.version))
    session.commit()
    try:
        vector_store.delete_version(document.kb_id, document.id, job.version)
    except Exception as exc:  # noqa: BLE001 - 清理失败不影响任务状态落库（残留的点检索时会被版本号过滤掉）
        logger.warning(f"清理向量失败 doc={document.id} v{job.version}: {exc}")
    if job.source_path and job.source_path != document.storage_path:
        Path(job.source_path).unlink(missing_ok=True)  # 没切换成功的新文件


def _finish(session: Session, job: IngestJob, document: Document, status: JobStatus, message: str) -> None:
    job.status = status
    job.message = message
    job.finished_at = utcnow()
    if status == JobStatus.succeeded:
        job.progress = 1.0
    if status != JobStatus.succeeded and document.version > 0:
        document.status = DocumentStatus.completed  # 更新失败 / 取消：旧版本仍然在线
    else:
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
        if document.version == job.version:  # 版本已切换，只差把任务标记完成
            _finish(session, job, document, JobStatus.succeeded, f"入库完成（第 {job.version} 版）")
            continue
        _cleanup(session, document, job)
        if job.cancel_requested:
            _finish(session, job, document, JobStatus.cancelled, "已取消")
        else:
            _finish(
                session,
                job,
                document,
                JobStatus.failed,
                "入库被中断（服务重启），请点「重新入库」" + _keep_note(document),
            )
    if jobs:
        logger.warning(f"Worker 启动：结束了 {len(jobs)} 个被中断的入库任务")
    return len(jobs)
