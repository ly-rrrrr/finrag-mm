# syntax=docker/dockerfile:1
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.13 /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

# 先只装依赖，源码变化时可以复用这一层缓存
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --locked --no-dev --no-install-project

# Worker 镜像安装 Docling（复杂版面解析）。先从 PyTorch 官方 CPU 源装 torch，避免拉取数 GB 的 CUDA 版本
ARG INSTALL_DOCLING=false
RUN --mount=type=cache,target=/root/.cache/uv \
    if [ "$INSTALL_DOCLING" = "true" ]; then \
      apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/* && \
      uv pip install --python /app/.venv/bin/python --index-url https://download.pytorch.org/whl/cpu torch torchvision && \
      uv pip install --python /app/.venv/bin/python "docling==2.158.0" && \
      /app/.venv/bin/python -c "import docling, torch; print('docling ok, torch', torch.__version__)"; \
    fi

COPY . .
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked --no-dev --inexact
# 构建期自检：生产依赖（不含 dev）下 API 与 Worker 的关键模块都能导入
RUN python -c "import app.main, app.worker.tasks, kombu.transport.redis"

EXPOSE 8000
# API：启动前执行数据库迁移；Worker 在 docker-compose 里覆盖 command
CMD ["sh", "-c", "alembic upgrade head && uvicorn app.main:app --host 0.0.0.0 --port 8000"]
