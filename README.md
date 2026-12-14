# FinRAG-MM

面向金融文档（年报、研报、银行流水、发票）的多模态 RAG 知识库。目标是把"上传 → 解析 → 切块 → 检索 → 问答 → 评测"做成一条可观测、可取消、可复现的完整链路。

> 当前进度：**M2 完整可用版已完成**：上传 → 入库（解析 / 图片描述 / 父子块 / 混合向量）→ 流式问答带引用。M3 做视觉检索、解析器对比、链路追踪与评测。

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
    API -->|混合检索| Q
    API -->|生成 / Rerank| LLM[模型网关<br/>OpenAI 兼容]
    W -->|VLM / Embedding| LLM
```

### 入库流水线

```
校验 → 解析 → 图片描述 → 切块 → 向量化 → 写索引
```

| 阶段 | 做什么 | 关键设计 |
| --- | --- | --- |
| 解析 | PDF 按页路由：文字页、规整表格、多栏页走 PyMuPDF4LLM；复杂表格（多层表头 / 合并单元格多）、无框线数字报表、扫描页走 Docling；矢量绘制的图表按区域渲染成图片；Word、PPT、Excel、Markdown、图片统一成 Block 序列 | Docling 只转换被路由的页（8 页一批，可取消），出错时这批退回快速解析；保留标题层级，表格转 Markdown，页眉页脚与重复 logo 去掉 |
| 图片描述 | VLM 把图表 / 表格截图转成文字 | 面积占比 < 4% 或短边 < 80px 的小图直接过滤；按图片 sha256 缓存描述，跨文档复用；线程池并发调用 |
| 切块 | 结构感知的父子块 | 父块不跨章节（~1800 字）；子块按句切分并整句重叠（~450 字）；表格、图片描述单独成块，长表格按行拆并重复表头 |
| 向量化 | 稠密：jina-embeddings-v3；稀疏：jieba 分词 + BM25 词频 | 稀疏向量的 IDF 由 Qdrant 服务端统计，不用自己维护倒排索引 |
| 写索引 | 子块写入 Qdrant，父块存 PostgreSQL | 新版本写完后原子切换（见下文增量更新）；失败或取消只清理正在构建的版本 |

每个阶段都会上报进度和耗时，任务详情里能看到"过滤了几张图、复用了几次描述、调用了几次 VLM"等统计，方便量化优化效果。

### 增量更新（切片级）

文档更新（同名上传、"新版本"按钮或重新入库）不会先删旧数据，而是像搜索引擎的索引切换一样做蓝绿发布：

1. **版本化构建**：每个任务分配单调递增的版本号，新版本的切片和向量都带上版本号写入；构建期间检索、切片查看只认文档当前的线上版本，旧版本照常可用。
2. **按内容指纹复用**：子块的检索文本（含标题、上下文）与 embedding 模型、维度一起算 sha256。与线上版本指纹相同的子块直接从 Qdrant 取回旧向量，只给新增 / 改动的子块调 embedding；配合 MinerU 结果、图片描述、上下文三层缓存，同一份文件重新入库几乎不调用模型。入库统计里能看到未变 / 新增 / 删除 / 复用的子块数。
3. **原子切换**：全部写完后在一个事务里（行锁）把文档指向新版本、替换文件信息、删除旧版本切片；提交后再删旧版本向量，残留的点也会被检索时的版本过滤挡掉。
4. **失败与幂等**：失败、取消、服务重启只清理正在构建的那一版，文档保持在旧版本；版本号不比线上新的任务（如消息被重复投递）直接作废；切换后才中断的任务在 Worker 启动时补记为成功。

### 问答链路

问答流程是一张 LangGraph 状态图（`app/services/rag_graph.py`）：

```
START → rewrite → retrieve → grade ─┬─ 精排分够高 ──────────────→ generate → END
                     ▲              └─ 精排最高分 < 阈值 → refine ┐
                     └────────────── 原问题 + 子查询多路召回 ◄────┘
```

- **rewrite**：多轮对话时把最新问题改写成可独立检索的问题；单轮直接跳过，不调用模型。
- **retrieve**：稠密 + 稀疏召回 → Qdrant RRF 融合 → Rerank 精排 → 父块回填。
- **grade**：不调用模型，只看精排最高分（`AGENTIC_MIN_SCORE`）。简单问题一轮结束，额外开销只花在检索没把握的问题上。
- **refine**：让模型把问题拆分 / 改写成 1–3 个检索查询（拆开对比项、补全公司和年份、换成财报术语），与原问题多路召回、按名次交替合并，**仍以原问题精排**，避免子查询把结果带偏。最多补检 `AGENTIC_MAX_ROUNDS` 轮。
- **generate**：拼上下文、流式生成；各节点通过 LangGraph custom stream 推送 `progress` / `citations` / `delta`，由 API 转成 SSE。
- `/search` 接口和离线评测用的是同一张图（去掉 generate），评测的就是线上链路。
- 补检默认关闭（`AGENTIC_RETRIEVAL=false`）：20 题评测里 35% 的题触发补检，命中率没有提升，每题多花 5–10 秒。图结构保留，换数据集后可用 `--agentic` 重新评估。

- 回答中用 `[1]` `[2]` 标注来源，前端点击即可查看原文（高亮命中的子块、显示文件名、页码、章节）。
- Rerank 服务不可用时自动退化为 RRF 排序，问答不中断。
- 每条回答记录检索轮次、每轮查询与最高分、检索 / 重排 / 首字 / 总耗时和 token 用量。

### 链路追踪（Langfuse，可选）

在 `.env` 填入 `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` 即开启，不填则完全不加载。每次问答是一条 trace（按对话聚合成 session），图里每个节点是一个 span，生成和 Embedding 调用通过 Langfuse 的 OpenAI 封装自动记录模型、token 和耗时，并挂在所在节点下。处理个人文档时可设 `LANGFUSE_CAPTURE_CONTENT=false`，只上报结构、耗时和 token，不上报问题、资料和回答原文。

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
| 文档解析 | PyMuPDF4LLM + Docling 按页路由 | PyMuPDF4LLM 每页 < 0.5 秒，规整表格也能切对；Docling 的表格结构识别更准但 CPU 上每页数秒，只用在 PyMuPDF 容易切错的复杂表格、无框线报表和扫描页。第一版把所有表格页和多栏页都交给 Docling，评测集 553 页路由了 341 页、入库 2.5 小时；按合并单元格判定复杂度后降到 134 页。模型本地离线加载 |
| 模型 | 生成 deepseek-v4-flash、VLM qwen3.5-35b-a3b、Embedding jina-embeddings-v3、Rerank gte-rerank-v2 | 通过 OpenAI 兼容网关调用，按性价比选择，全部可在 `.env` 中替换 |
| 编排 | LangGraph | 问答是带条件分支和循环的多步流程（按精排分决定是否改写补检），用状态图表达比手写 if/while 清楚，节点可单测、可流式输出 |
| 观测 | Langfuse（OpenTelemetry） | 开源、可自托管；每次问答的节点耗时、模型 token 与成本可追踪；支持只上报元数据保护隐私 |
| 前端 | Vue 3 + TypeScript + Vite + Element Plus + Pinia | 组合式 API + 类型检查；管理后台类组件齐全 |
| 工程化 | uv、ruff、pytest、GitHub Actions、Docker Compose | 依赖锁定、统一格式、一键启动 |

## 快速开始（Docker）

需要 Docker Desktop。

```bash
cp .env.example .env
# 编辑 .env：至少填写 JWT_SECRET（32 位以上）和 LLM_API_KEY
docker compose up -d --build
```

Docling 模型需预先下载到 `data/models/docling`（约 760 MB，Worker 容器只读挂载、离线加载）：

```bash
pip install docling
docling-tools models download -o data/models/docling layout tableformer picture_classifier rapidocr
```

没有下载模型时，PDF 会全部走 PyMuPDF4LLM，入库统计里会注明 "Docling 不可用"。

打开 <http://localhost:8080>，用 `.env` 里的 `ADMIN_USERNAME` / `ADMIN_PASSWORD` 登录。

Windows 上也可以直接双击脚本：

| 脚本 | 作用 |
| --- | --- |
| `start.bat` | 一键启动：必要时先拉起 Docker Desktop，等后端就绪后自动打开页面；`start.bat build` 在 `git pull` 后重新构建 |
| `stop.bat` | 停止并移除容器（`docker compose down`），数据保存在数据卷里不会丢 |
| `logs.bat` | 查看后端和 Worker 的实时日志；`logs.bat worker` 只看某个服务 |

macOS / Linux 用 `./start.sh`（`./start.sh build` 重新构建），停止用 `docker compose down`。

> 注意：`docker compose down -v` 会连同数据卷一起删除（数据库、向量、上传文件全部清空），只在想彻底重置时使用。

| 服务 | 地址 |
| --- | --- |
| 前端 | http://localhost:8080 |
| API 文档 | http://localhost:8001/docs |
| 健康检查 | http://localhost:8001/api/health |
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
uv run pytest -q        # SQLite + 进程内 Qdrant + 假模型，不依赖外部服务
```

## API 概览

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| POST | `/api/auth/login` | 登录，返回 JWT |
| GET | `/api/auth/me` | 当前用户 |
| GET / POST | `/api/knowledge-bases` | 知识库列表 / 新建 |
| GET / PATCH / DELETE | `/api/knowledge-bases/{id}` | 查看 / 修改 / 删除（同时删除向量和文件） |
| GET / POST | `/api/knowledge-bases/{id}/documents` | 文档列表 / 上传（同库内容去重；同名文件作为新版本） |
| POST | `/api/documents/{id}/versions` | 上传新版本（增量更新，完成后切换） |
| POST | `/api/documents/{id}/reingest` | 重新入库（失败、取消后重试或更换配置；未变切片复用向量） |
| DELETE | `/api/documents/{id}` | 删除文档及其向量 |
| GET | `/api/jobs/{id}` | 入库任务进度 |
| POST | `/api/jobs/{id}/cancel` | 取消入库任务 |
| GET / POST | `/api/knowledge-bases/{id}/conversations` | 对话列表 / 新建对话 |
| GET | `/api/conversations/{id}/messages` | 对话历史（含引用与耗时） |
| POST | `/api/conversations/{id}/messages` | 提问，SSE 流式返回 `citations` → `delta` → `done` |
| POST | `/api/knowledge-bases/{id}/search` | 只检索不生成，用于调试召回和离线评测 |
| GET | `/api/health` | 数据库、Redis、Qdrant 健康状态 |

## 目录结构

```
backend/
  app/
    api/            路由与依赖（认证、知识库、文档、任务、健康检查）
    core/           配置、安全
    db/             数据库会话
    models/         ORM 模型
    ingest/         文档解析、父子块切分
    services/       模型客户端、稀疏向量、Qdrant 封装、检索、问答图（LangGraph）、链路追踪、文件存储
    worker/         Celery 应用、流水线框架与各入库阶段
  evaluation/       评测集生成（prepare）与评测、对比报告（run）
  alembic/          数据库迁移
  tests/            API 与流水线测试
frontend/
  src/api           axios 封装与接口类型
  src/views         登录、知识库列表、知识库详情（上传 / 进度 / 统计）、问答页（流式 / 引用）
docker-compose.yml
```

## 评测

20 道题：ViDoRe V3 金融子集 10 道英文题（美国银行 2024 年 10-K 全本 305 页）+ FinRAGBench-V 10 道中文题（10 份年报 / 研报，各取答案页前后 12 页）。题型覆盖表格计算、表格比较、图表抽取、图表计算和文本问答。

评测全程走真实 API（入库 → 检索 → 流式问答），所以测到的就是前端用户看到的效果。

```bash
# 评测集放在 data/eval/finrag20/（questions.json + docs/*.pdf），由 evaluation/prepare.py 从原始数据集生成
# 1. 入库：每种入库配置建一个知识库，只需做一次
docker compose exec backend python -m evaluation.run ingest --kb eval-auto --parser auto
docker compose exec backend python -m evaluation.run ingest --kb eval-fast --parser fast   # 不用 Docling 的对照组

# 2. 评测：检索配置用参数切换，不用重新入库
docker compose exec backend python -m evaluation.run run --kb eval-auto --tag auto-hybrid-rerank
docker compose exec backend python -m evaluation.run run --kb eval-auto --tag auto-hybrid --no-rerank
docker compose exec backend python -m evaluation.run run --kb eval-auto --tag auto-dense --mode dense --no-rerank
docker compose exec backend python -m evaluation.run run --kb eval-auto --tag auto-agentic --agentic   # 自适应补检默认关闭
docker compose exec backend python -m evaluation.run run --kb eval-fast --tag fast-hybrid-rerank

# 3. 汇总：生成 data/eval/results/compare.md（裁判规则升级后先 rejudge 给旧结果重新打分）
docker compose exec backend python -m evaluation.run rejudge
docker compose exec backend python -m evaluation.run compare
```

| 指标 | 含义 |
| --- | --- |
| Hit@1 / 3 / 8 | 前 k 条检索结果中包含标准页（文件 + 页码）的题目比例 |
| Hit@8±1 | 允许 1 页偏差（FinRAGBench 的页码来自截图编号，个别与 PDF 页码差 1） |
| MRR | 首个命中结果排名倒数的平均 |
| 补检率 | 精排分偏低、触发自适应补检的题目比例 |
| 答案准确率 / 平均分 | 裁判模型（`JUDGE_MODEL`）对照参考答案打 0 / 1 / 2 分，准确率为 2 分占比 |
| 引用命中 | 回答附带的引用里是否包含标准页 |
| 检索 / 重排 / 首字 / 总耗时 | 毫秒，取 20 题平均 |

`--no-answer` 只测检索（不调用生成和裁判模型，几乎零成本）；`--limit 3` 先跑 3 题试通流程。

## 路线图

- [x] **M1 骨架**：认证、知识库与文档管理、可取消的异步入库任务、前端管理页、CI、Docker Compose
- [x] **M2 完整可用版**：多格式解析、图片过滤与描述缓存、父子块、混合检索 + Rerank、流式问答带引用、问答页
- [ ] **M3 优化与评测**（已完成：20 题评测与消融开关、LangGraph 自适应检索、Langfuse 追踪）：视觉检索（页面截图多向量）、MinerU 接入与解析器对比、LangGraph 自适应检索、Langfuse 追踪；在 ViDoRe V3 金融子集 + FinRAGBench-V 中文子集（约 20 题）上量化各项改动

## 数据与隐私

上传文件、评测数据和本地 `.env` 都在 `.gitignore` 中，不会进入仓库。个人金融文档只在本地处理。
