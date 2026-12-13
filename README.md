# FinRAG-MM

面向金融文档（年报、研报、银行流水、发票）的多模态 RAG 知识库。目标是把"上传 → 解析 → 切块 → 检索 → 问答 → 评测"做成一条可观测、可取消、可复现的完整链路。

> 当前进度：**M1 项目骨架已完成**（认证、知识库、文档上传、可取消的异步入库任务、前端管理页）。解析、检索与问答在 M2–M3 接入，见下方路线图。

## 架构

```mermaid
flowchart LR
    UI[Vue 3 前端] -->|/api| API[FastAPI]
    API --> PG[(PostgreSQL<br/>元数据 / 任务状态)]
    API -->|投递任务| R[(Redis)]
    R --> W[Celery Worker<br/>入库流水线]
    W --> PG
    W --> Q[(Qdrant<br/>稠密 + 稀疏向量)]
    W -.可选.-> M[本机 MinerU 服务]
    API -->|检索 M3| Q
```

- **API 与入库解耦**：上传只负责落盘、按内容 sha256 去重、创建任务；解析等重活在 Worker 里跑，API 始终秒回。
- **入库流水线**按阶段执行（校验 → 解析 → 切块 → 向量化 → 写索引），每个阶段带权重，前端看到的是统一的 0–100% 进度和当前阶段。
- **协作式取消**：排队中的任务直接撤销；运行中的任务在下一次上报进度时检测到取消标记并退出，同时清理已写入的向量，不留脏数据。
- **每个知识库一个 Qdrant collection**，同时存稠密向量和稀疏向量，检索时由 Qdrant 服务端做 RRF 融合，不再需要自己维护 BM25 索引。

## 技术选型

| 模块 | 选择 | 理由 |
| --- | --- | --- |
| Web 框架 | FastAPI + Pydantic v2 | 异步、类型驱动、自带 OpenAPI 文档 |
| 数据库 | PostgreSQL 16 + SQLAlchemy 2（async）+ Alembic | JSONB 存入库配置和统计；迁移可回滚，CI 中校验模型与迁移一致 |
| 任务队列 | Celery + Redis | 重试、撤销、`acks_late` 防丢任务；跑在 Linux 容器里 |
| 向量库 | Qdrant | 原生混合检索（dense + sparse + RRF）、payload 过滤、多向量（为视觉检索预留） |
| 文档解析（M2） | Docling（默认）/ MinerU（可选） | Docling CPU 可跑、自带版面分析与图片过滤；MinerU 对中文表格更强，以 HTTP 服务方式接入 |
| 编排与观测（M3） | LangGraph + Langfuse | 可控的多步检索流程；每次问答的检索、重排、生成耗时与成本可追踪 |
| 前端 | Vue 3 + TypeScript + Vite + Element Plus + Pinia | 组合式 API + 类型检查；管理后台类组件齐全 |
| 工程化 | uv、ruff、pytest、GitHub Actions、Docker Compose | 依赖锁定、统一格式、一键启动 |

## 快速开始（Docker）

需要 Docker Desktop。

```bash
cp .env.example .env
# 编辑 .env：至少填写 JWT_SECRET（32 位以上）
docker compose up -d --build
```

打开 <http://localhost:8080>，用 `.env` 里的 `ADMIN_USERNAME` / `ADMIN_PASSWORD` 登录。

| 服务 | 地址 |
| --- | --- |
| 前端 | http://localhost:8080 |
| API 文档 | http://localhost:8000/docs |
| 健康检查 | http://localhost:8000/api/health |
| Qdrant 控制台 | http://localhost:6333/dashboard |

## 本地开发

只用 Docker 跑依赖，前后端在本机跑，改代码即时生效：

```bash
docker compose up -d postgres redis qdrant

# 后端
cd backend
cp .env.example .env
uv sync
uv run alembic upgrade head
uv run uvicorn app.main:app --reload          # 终端 1
uv run celery -A app.worker.celery_app worker -l info --pool=solo   # 终端 2（Windows 本机需 --pool=solo）

# 前端
cd frontend
npm install
npm run dev                                    # http://localhost:5173
```

测试与检查：

```bash
cd backend
uv run ruff check . && uv run ruff format --check .
uv run pytest -q        # 使用 SQLite，不依赖外部服务
```

## API 概览

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| POST | `/api/auth/login` | 登录，返回 JWT |
| GET | `/api/auth/me` | 当前用户 |
| GET / POST | `/api/knowledge-bases` | 知识库列表 / 新建 |
| GET / PATCH / DELETE | `/api/knowledge-bases/{id}` | 查看 / 修改 / 删除（同时删除向量和文件） |
| GET / POST | `/api/knowledge-bases/{id}/documents` | 文档列表 / 上传（同库内容去重） |
| POST | `/api/documents/{id}/reingest` | 重新入库（失败、取消后重试或更换配置） |
| DELETE | `/api/documents/{id}` | 删除文档及其向量 |
| GET | `/api/jobs/{id}` | 入库任务进度 |
| POST | `/api/jobs/{id}/cancel` | 取消入库任务 |
| GET | `/api/health` | 数据库、Redis、Qdrant 健康状态 |

## 目录结构

```
backend/
  app/
    api/            路由与依赖（认证、知识库、文档、任务、健康检查）
    core/           配置、安全
    db/             数据库会话
    models/         ORM 模型
    services/       文件存储、Qdrant 封装、任务投递
    worker/         Celery 应用、入库流水线框架
  alembic/          数据库迁移
  tests/            API 与流水线测试
frontend/
  src/api           axios 封装与接口类型
  src/views         登录、知识库列表、知识库详情（上传 / 进度 / 取消）
docker-compose.yml
```

## 路线图

- [x] **M1 骨架**：认证、知识库与文档管理、可取消的异步入库任务、前端管理页、CI、Docker Compose
- [ ] **M2 入库流水线**：Docling / MinerU 解析、结构感知切块（父子块）、图片过滤与按内容哈希复用、VLM 描述并发、Embedding 写入 Qdrant
- [ ] **M3 检索与问答**：稠密 + 稀疏混合检索、Rerank、父块回填、LangGraph 编排、SSE 流式回答与引用、Langfuse 追踪
- [ ] **M4 视觉检索**：页面截图多向量检索，处理图表密集页面
- [ ] **M5 评测与收尾**：ViDoRe V3 金融子集 + FinRAGBench-V 中文子集（约 20 题）上对比不同解析器与检索配置；前端问答页

## 数据与隐私

上传文件、评测数据和本地 `.env` 都在 `.gitignore` 中，不会进入仓库。个人金融文档只在本地处理。
