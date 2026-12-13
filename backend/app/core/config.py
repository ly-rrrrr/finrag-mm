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

    # Celery
    celery_task_always_eager: bool = False


@lru_cache
def get_settings() -> Settings:
    return Settings()
