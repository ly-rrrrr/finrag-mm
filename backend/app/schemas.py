from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.models import DocumentStatus, JobStatus


class ORMModel(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class Token(BaseModel):
    access_token: str
    token_type: str = "bearer"


class UserOut(ORMModel):
    id: int
    username: str
    is_admin: bool


class KnowledgeBaseCreate(BaseModel):
    name: str = Field(min_length=1, max_length=128)
    description: str | None = None
    config: dict = Field(default_factory=dict)


class KnowledgeBaseUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=128)
    description: str | None = None
    # 与已有配置合并；值为 null 的键删除（恢复默认）。检索相关：top_n（精排后返回几条）、candidates（召回候选数）
    config: dict | None = None


class KnowledgeBaseOut(ORMModel):
    id: int
    name: str
    description: str | None
    config: dict
    created_at: datetime
    document_count: int = 0


class IngestJobOut(ORMModel):
    id: int
    document_id: int
    status: JobStatus
    stage: str | None
    progress: float
    message: str | None
    cancel_requested: bool
    version: int = 1  # 这个任务构建的版本号
    stats: dict
    started_at: datetime | None
    finished_at: datetime | None


class DocumentOut(ORMModel):
    id: int
    kb_id: int
    filename: str
    file_type: str
    file_size: int
    status: DocumentStatus
    chunk_count: int
    page_count: int | None
    version: int = 0  # 当前上线的版本，0 = 还没有成功入库过
    created_at: datetime
    updated_at: datetime | None = None
    latest_job: IngestJobOut | None = None


class ConversationCreate(BaseModel):
    title: str | None = Field(default=None, max_length=255)


class ConversationOut(ORMModel):
    id: int
    kb_id: int
    title: str
    created_at: datetime
    updated_at: datetime


class MessageOut(ORMModel):
    id: int
    role: str
    content: str
    citations: list
    stats: dict
    created_at: datetime


class RetrievalOptions(BaseModel):
    """检索策略，默认即线上配置；评测时用于消融对比。

    extra="forbid"：传了不认识的参数直接 422，避免评测以为换了配置、实际被悄悄忽略。
    """

    model_config = ConfigDict(extra="forbid")

    mode: Literal["hybrid", "dense", "sparse"] = "hybrid"
    rerank: bool = True
    top_n: int | None = Field(default=None, ge=1, le=50)
    candidates: int | None = Field(
        default=None, ge=5, le=200
    )  # 精排前召回多少条；None 用 RETRIEVE_CANDIDATES
    agentic: bool | None = None  # 自适应补检；None 表示用服务端配置 AGENTIC_RETRIEVAL
    rerank_model: str | None = Field(default=None, max_length=100)  # 精排模型；None 用 RERANK_MODEL
    dedupe: bool | None = None  # 精排后按父块去重；None 用 DEDUPE_PARENTS
    context_notes: bool | None = None  # 生成时附上下文说明；None 用 ANSWER_CONTEXT_NOTES


class AskRequest(BaseModel):
    content: str = Field(min_length=1, max_length=4000)
    retrieval: RetrievalOptions = Field(default_factory=RetrievalOptions)


class SearchRequest(RetrievalOptions):
    query: str = Field(min_length=1, max_length=2000)


class ChunkOut(ORMModel):
    id: int
    parent_id: int | None
    level: str
    source_type: str
    heading: str | None
    content: str
    page_start: int | None
    page_end: int | None
    image_sha256: str | None = None
    context: str | None = None


class ChunkPage(BaseModel):
    total: int
    counts: dict[str, int]  # 各类型子块数量：text / table / image
    items: list[ChunkOut]
