from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """应用配置，全部来自环境变量或 .env 文件。"""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "FinRAG-MM"
    env: str = "dev"  # dev | test | prod

    # 数据库：API 用异步驱动，Worker 用同步驱动
    database_url: str = "postgresql+asyncpg://finrag:finrag@localhost:5432/finrag"
    database_url_sync: str = "postgresql+psycopg://finrag:finrag@localhost:5432/finrag"

    redis_url: str = "redis://localhost:6379/0"
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str | None = None
    # 设置后使用嵌入式 Qdrant（数据存本地目录，仅限单进程调试，需配合 CELERY_TASK_ALWAYS_EAGER）
    qdrant_path: str | None = None

    # 认证
    jwt_secret: str = Field(default="change-me-in-production-please-32b", min_length=32)
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = 60 * 24
    admin_username: str = "admin"
    admin_password: str = "admin123"

    # 文件存储
    upload_dir: Path = Path("data/uploads")
    max_upload_mb: int = 100
    allowed_extensions: tuple[str, ...] = (
        ".pdf",
        ".docx",
        ".pptx",
        ".xlsx",
        ".md",
        ".txt",
        ".png",
        ".jpg",
        ".jpeg",
    )

    # 前端开发服务器地址（生产环境由 Nginx 同源反代，不需要 CORS）
    cors_origins: list[str] = ["http://localhost:5173"]

    # —— 模型服务（OpenAI 兼容网关，默认 inferera）——
    llm_base_url: str = "https://api.inferera.com/v1"
    llm_api_key: str | None = None
    llm_timeout: float = 60.0
    chat_model: str = "deepseek-v4-flash-0731"
    vlm_model: str = "qwen3.5-35b-a3b"
    embedding_model: str = "jina-embeddings-v3"
    embedding_dim: int = 1024
    embedding_batch_size: int = 32
    rerank_model: str = "gte-rerank-v2"
    judge_model: str = "gpt-4.1-mini"  # 评测裁判
    # 透传给模型的额外参数（JSON）。deepseek-v4 / qwen3.5 默认开启思考模式：会先输出成千上万个推理 token，
    # 首字延迟从几秒变成几十秒，还会占满 max_tokens 导致改写 / 图片描述返回空。RAG 场景默认关闭
    chat_extra_body: dict = {"thinking": {"type": "disabled"}}
    vlm_extra_body: dict = {"enable_thinking": False}

    # —— 入库 ——
    # PDF 解析：auto = 按页路由（简单页 PyMuPDF4LLM，表格 / 扫描 / 多栏页 Docling）；fast = 全部 PyMuPDF4LLM；
    # docling = 全部 Docling；mineru = 整份交给本机 mineru-api（不可用时退回 fast）。
    # Docling 未安装或模型目录不可用时自动退回 fast
    pdf_parser: str = "mineru"
    # MinerU 本地服务（data/mineru-venv 里的 mineru-api，start.bat 负责启动）。容器内通过 host.docker.internal 访问
    mineru_api_url: str = "http://host.docker.internal:8010"
    mineru_tier: str = (
        "basic"  # basic = 版面 + OCR + 表格小模型（CPU 可用）；standard 额外加载 1.2B VLM，CPU 上很慢
    )
    mineru_api_key: str | None = None
    mineru_timeout: int = 3600
    mineru_sec_per_page: float = 2.0  # 只用来估算进度条
    mineru_cache: bool = True  # 按 文件哈希 + 档位 + OCR 模式 缓存 MinerU 结果，重新入库不再重复解析
    # 文字层乱码比例超过它就让 MinerU 走 OCR（德勤那份报告约 75%，正常文档 < 1%）
    garbled_text_threshold: float = 0.1
    docling_artifacts_path: str | None = None
    docling_batch_pages: int = 8
    # 哪些表格页交给 Docling：complex = 只有合并单元格多的复杂表格；all = 所有带框线的表格页（第一版策略）
    docling_tables: str = "complex"
    # TableFormer 模式：fast 比 accurate 快 2–3 倍；线程数默认按 CPU 核数除以 Worker 并发数
    docling_table_mode: str = "fast"
    docling_num_threads: int | None = None
    worker_concurrency: int = 2
    # 图片过滤：面积占页面比例低于阈值、或短边像素过小的图片（logo、图标、装饰线）不送 VLM
    image_min_area_ratio: float = 0.04
    image_min_side_px: int = 80
    vlm_concurrency: int = 4
    vlm_enabled: bool = True
    # 研报里的图表多是矢量路径画的（不是嵌入图片），按区域渲染成 PNG 交给 VLM 描述
    vector_charts_enabled: bool = True
    # 上下文增强（Contextual Retrieval）：入库时让 LLM 给每个父块写 1–2 句"这段在讲什么"，
    # 拼进子块的向量化 / BM25 / 精排文本，解决表格、无主语段落脱离上下文后检索不到的问题
    chunk_context_enabled: bool = True
    # tables：只给含表格的父块做（表格是精排最容易误判的地方，正文自带完整句子）；all：全部父块
    chunk_context_scope: str = "tables"
    chunk_context_model: str | None = None  # 默认用 CHAT_MODEL
    chunk_context_concurrency: int = 8
    parent_chunk_chars: int = 1800
    child_chunk_chars: int = 450
    child_chunk_overlap: int = 60

    # —— 检索与问答 ——
    retrieve_candidates: int = 30  # 稠密、稀疏各取多少候选再做 RRF 融合
    rerank_top_n: int = 8
    max_context_chars: int = 12000
    dedupe_parents: bool = True  # 精排后同一父块只留一个子块，把名额让给其他段落
    history_turns: int = 3
    # 自适应检索（LangGraph）：精排最高分低于阈值时，让大模型改写 / 拆分问题再检索，最多补检 agentic_max_rounds 轮。
    # 默认关闭：20 题评测里触发了 35%，没有一题因此多命中，却给这些题多花 5–10 秒（漏检主要因为表格 / 图表内容
    # 没解析进库，而不是问法不对）。保留开关，换了数据集可以再评
    # 问答时回看原图：精排结果里有图表切块时，把原图和问题一起交给 VLM 定向读取，结果拼进上下文。
    # 入库时的图片描述是"通用转写"，问题关心的那个数值可能没写、或读错了系列
    answer_vision_reread: bool = True
    # 生成时是否把入库时写的上下文说明一起给大模型。默认关：说明是按整个父块写的，父块里有多张表时会以偏概全
    # （工行题：说明写"本集团"，模型就认定没有"本行"的数据）；Anthropic 的 Contextual Retrieval 也只把它用于检索
    answer_context_notes: bool = False
    answer_vision_max_images: int = 2
    answer_vision_timeout: float = 30.0
    agentic_retrieval: bool = False
    agentic_min_score: float = 0.3
    agentic_max_rounds: int = 1

    # —— 链路追踪（Langfuse，可选）——
    # 填了公钥和私钥才开启；LANGFUSE_CAPTURE_CONTENT=false 时只上报耗时、token 和结构，不上报问题、文档和回答原文
    langfuse_public_key: str | None = None
    langfuse_secret_key: str | None = None
    langfuse_base_url: str = "https://cloud.langfuse.com"
    langfuse_capture_content: bool = True

    # Celery
    celery_task_always_eager: bool = False


@lru_cache
def get_settings() -> Settings:
    return Settings()
