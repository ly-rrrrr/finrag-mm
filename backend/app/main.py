from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger
from sqlalchemy import select

from app.api.router import api_router
from app.core.config import get_settings
from app.core.security import hash_password
from app.db.session import get_async_sessionmaker
from app.models import User
from app.services import tracing


async def ensure_admin() -> None:
    """首次启动时创建管理员账号（表结构由 Alembic 迁移负责，这里不建表）。"""
    settings = get_settings()
    async with get_async_sessionmaker()() as db:
        if await db.scalar(select(User).where(User.username == settings.admin_username)):
            return
        db.add(
            User(
                username=settings.admin_username,
                hashed_password=hash_password(settings.admin_password),
                is_admin=True,
            )
        )
        await db.commit()
        logger.info(f"已创建管理员账号 {settings.admin_username}")


@asynccontextmanager
async def lifespan(_: FastAPI):
    settings = get_settings()
    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    await ensure_admin()
    tracing.client()
    yield
    tracing.shutdown()


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(title=settings.app_name, version="0.1.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(api_router)
    return app


app = create_app()
