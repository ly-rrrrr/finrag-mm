"""ORM 模型。

- User：用户
- KnowledgeBase：知识库，归属某个用户
- Document：知识库中的一份文件
- IngestJob：一次入库任务（解析 → 切块 → 向量化），带进度、阶段与取消标记
"""

import enum
from datetime import UTC, datetime

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Enum,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

JSONType = JSON().with_variant(JSONB(), "postgresql")


def utcnow() -> datetime:
    return datetime.now(UTC)


class Base(DeclarativeBase):
    pass


class TimestampMixin:
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)


class User(TimestampMixin, Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    username: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    hashed_password: Mapped[str] = mapped_column(String(128))
    is_admin: Mapped[bool] = mapped_column(Boolean, default=False)

    knowledge_bases: Mapped[list["KnowledgeBase"]] = relationship(back_populates="owner")


class KnowledgeBase(TimestampMixin, Base):
    __tablename__ = "knowledge_bases"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(128))
    description: Mapped[str | None] = mapped_column(Text, default=None)
    owner_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    # 入库配置（解析器、切块策略、Embedding 模型等），按知识库保存，便于做对比实验
    config: Mapped[dict] = mapped_column(JSONType, default=dict)

    owner: Mapped[User] = relationship(back_populates="knowledge_bases")
    documents: Mapped[list["Document"]] = relationship(
        back_populates="knowledge_base", cascade="all, delete-orphan"
    )


class DocumentStatus(enum.StrEnum):
    pending = "pending"
    processing = "processing"
    completed = "completed"
    failed = "failed"
    cancelled = "cancelled"


class Document(TimestampMixin, Base):
    __tablename__ = "documents"
    # 同一知识库内按内容去重，数据库层兜底并发上传同一文件的竞态
    __table_args__ = (UniqueConstraint("kb_id", "sha256", name="uq_documents_kb_sha256"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    kb_id: Mapped[int] = mapped_column(ForeignKey("knowledge_bases.id", ondelete="CASCADE"), index=True)
    filename: Mapped[str] = mapped_column(String(255))
    storage_path: Mapped[str] = mapped_column(String(512))
    file_type: Mapped[str] = mapped_column(String(16))
    file_size: Mapped[int] = mapped_column(Integer, default=0)
    sha256: Mapped[str] = mapped_column(String(64), index=True)
    status: Mapped[DocumentStatus] = mapped_column(
        Enum(DocumentStatus, native_enum=False, length=16), default=DocumentStatus.pending
    )
    chunk_count: Mapped[int] = mapped_column(Integer, default=0)
    page_count: Mapped[int | None] = mapped_column(Integer, default=None)
    # 当前对外检索的版本。新版本在后台构建（切片 version = 新版本号），完成后一次性切换到新版本；
    # 构建期间检索只认这个版本号，旧版本照常可用。0 表示还没有成功入库过
    version: Mapped[int] = mapped_column(Integer, default=0)

    knowledge_base: Mapped[KnowledgeBase] = relationship(back_populates="documents")
    jobs: Mapped[list["IngestJob"]] = relationship(back_populates="document", cascade="all, delete-orphan")
    chunks: Mapped[list["Chunk"]] = relationship(cascade="all, delete-orphan", passive_deletes=True)


class JobStatus(enum.StrEnum):
    queued = "queued"
    running = "running"
    succeeded = "succeeded"
    failed = "failed"
    cancelled = "cancelled"

    @property
    def is_finished(self) -> bool:
        return self in (JobStatus.succeeded, JobStatus.failed, JobStatus.cancelled)


class IngestJob(TimestampMixin, Base):
    __tablename__ = "ingest_jobs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    document_id: Mapped[int] = mapped_column(ForeignKey("documents.id", ondelete="CASCADE"), index=True)
    celery_task_id: Mapped[str | None] = mapped_column(String(64), default=None)
    status: Mapped[JobStatus] = mapped_column(
        Enum(JobStatus, native_enum=False, length=16), default=JobStatus.queued
    )
    stage: Mapped[str | None] = mapped_column(String(32), default=None)  # parse | chunk | embed | index
    progress: Mapped[float] = mapped_column(Float, default=0.0)  # 0.0 ~ 1.0
    message: Mapped[str | None] = mapped_column(Text, default=None)
    cancel_requested: Mapped[bool] = mapped_column(Boolean, default=False)
    # 各阶段耗时、调用次数等统计，用于优化前后对比
    stats: Mapped[dict] = mapped_column(JSONType, default=dict)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), default=None)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), default=None)
    # 这次要构建的版本号；上传了新文件时记下新文件，成功后才替换文档的文件信息
    version: Mapped[int] = mapped_column(Integer, default=1)
    source_path: Mapped[str | None] = mapped_column(String(512), default=None)
    source_sha256: Mapped[str | None] = mapped_column(String(64), default=None)
    source_size: Mapped[int | None] = mapped_column(Integer, default=None)

    document: Mapped[Document] = relationship(back_populates="jobs")


class Chunk(Base):
    """切块。父块（parent）保存完整章节上下文，子块（child）用于向量检索。

    向量只写子块；检索命中子块后，按 parent_id 回填父块文本给大模型，兼顾"检索准"和"上下文全"。
    Qdrant 的点 id 直接使用子块 id。
    """

    __tablename__ = "chunks"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    document_id: Mapped[int] = mapped_column(ForeignKey("documents.id", ondelete="CASCADE"), index=True)
    parent_id: Mapped[int | None] = mapped_column(
        ForeignKey("chunks.id", ondelete="CASCADE"), index=True, default=None
    )
    level: Mapped[str] = mapped_column(String(8))  # parent | child
    source_type: Mapped[str] = mapped_column(String(8), default="text")  # text | table | image
    heading: Mapped[str | None] = mapped_column(Text, default=None)  # 标题路径，如 "第1章 > 1.1 收入构成"
    content: Mapped[str] = mapped_column(Text)
    page_start: Mapped[int | None] = mapped_column(Integer, default=None)  # 从 1 开始
    page_end: Mapped[int | None] = mapped_column(Integer, default=None)
    # 图片切块对应的原图（按内容 sha256 存在 UPLOAD_DIR/images/ 下），问答时可以带原图回看
    image_sha256: Mapped[str | None] = mapped_column(String(64), default=None)
    context: Mapped[str | None] = mapped_column(Text, default=None)  # LLM 写的检索用上下文，原文不变
    version: Mapped[int] = mapped_column(Integer, default=1, index=True)  # 属于文档的哪个版本
    # 子块的检索文本哈希（含 embedding 模型）：新旧版本哈希相同的子块直接复用向量，不再调 embedding
    content_hash: Mapped[str | None] = mapped_column(String(64), default=None)


class ImageCaption(Base):
    """图片描述缓存：按图片内容 sha256 复用，同一张图（页眉 logo、跨文档重复的图表）只调用一次 VLM。"""

    __tablename__ = "image_captions"

    sha256: Mapped[str] = mapped_column(String(64), primary_key=True)
    model: Mapped[str] = mapped_column(String(64))
    caption: Mapped[str] = mapped_column(Text)  # 空字符串表示 VLM 判定为无信息量的装饰图
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class ChunkContextCache(Base):
    """父块上下文缓存：键 = sha256(模型#版本 + 文档标题 + 章节 + 正文)，重新入库同一份文档不再调用 LLM。"""

    __tablename__ = "chunk_contexts"

    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    context: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class Conversation(TimestampMixin, Base):
    __tablename__ = "conversations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    kb_id: Mapped[int] = mapped_column(ForeignKey("knowledge_bases.id", ondelete="CASCADE"), index=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    title: Mapped[str] = mapped_column(String(255), default="新对话")

    messages: Mapped[list["Message"]] = relationship(
        back_populates="conversation", cascade="all, delete-orphan", order_by="Message.id"
    )


class Message(Base):
    __tablename__ = "messages"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    conversation_id: Mapped[int] = mapped_column(
        ForeignKey("conversations.id", ondelete="CASCADE"), index=True
    )
    role: Mapped[str] = mapped_column(String(16))  # user | assistant
    content: Mapped[str] = mapped_column(Text)
    # 助手消息的引用列表与耗时统计（检索 / 重排 / 首字 / 总耗时、token 数）
    citations: Mapped[list] = mapped_column(JSONType, default=list)
    stats: Mapped[dict] = mapped_column(JSONType, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    conversation: Mapped[Conversation] = relationship(back_populates="messages")
