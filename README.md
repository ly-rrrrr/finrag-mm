# FinRAG-MM

面向金融文档（年报、研报、银行流水、发票）的多模态 RAG 知识库。目标是把"上传 → 解析 → 切块 → 检索 → 问答 → 评测"做成一条可观测、可取消、可复现的完整链路。

> 当前进度：M1 骨架、M2 完整可用版、M3 优化与评测均已完成（MinerU 版面解析、表格/图表专项处理、上下文增强、切片级增量更新、LangGraph 问答图、Langfuse 追踪、可复现评测）。20 题开发集上答案准确率从第一版的 40% 提升到 70%；在没参与调参的 50 题保留集上，检索 Hit@8 92%、答案准确率 64%（换 qwen3-reranker-8b 精排为 70%），见[评测](#评测)。

## 架构

```mermaid
flowchart LR
    UI[Vue 3 前端] -->|/api| API[FastAPI]
    API --> PG[(PostgreSQL<br/>元数据 / 任务状态)]
    API -->|投递任务| R[(Redis)]
    R --> W[Celery Worker<br/>入库流水线]
    W --> PG
    W --> Q[(Qdrant<br/>稠密 + 稀疏向量)]
    W -->|PDF| M[本机 MinerU 服务<br/>版面 / 表格 / OCR]
    API -->|混合检索| Q
    API -->|生成 / Rerank| LLM[模型网关<br/>OpenAI 兼容]
    W -->|VLM / Embedding| LLM
```

### 入库流水线

```
校验 → 解析 → 图片描述 → 切块 → 上下文增强 → 向量化 → 写索引（版本切换）
```

| 阶段 | 做什么 | 关键设计 |
| --- | --- | --- |
| 解析 | PDF 默认整份交给本机 MinerU（版面分析 + 表格结构 + OCR），把它的结构化输出转成统一的 Block 序列；Word、PPT、Excel、Markdown、图片走各自的解析器 | 表格 HTML 展开合并单元格、多行表头合并成"期末余额·账面余额"式列名、跨页续表拼接；文字层乱码率 ≥ 10%（缺 ToUnicode 的 PDF）时自动改走 OCR；结构检测发现表格被切坏（一个单元格挤了多个数字）时改用截图交给 VLM 转写；MinerU 结果按文件哈希缓存，不可用时退回 PyMuPDF4LLM。另保留 PyMuPDF4LLM / Docling 按页路由（`PDF_PARSER=auto`）作对照 |
| 图片描述 | VLM 把图表、坏表截图转成文字（转写式提示词：先抄标题和数值，不做推断） | 面积占比 < 4% 或短边 < 80px 的小图直接过滤；按图片 sha256 + 模型 + 提示词版本缓存描述，跨文档复用；线程池并发调用 |
| 切块 | 结构感知的父子块 | 表格 / 图片前的表名、单位行和后面的注释先绑到表格上再分组，避免"表名在上一块、数字在下一块"；父块不跨章节（~1800 字）；子块按句切分并整句重叠（~450 字）；长表格按行拆并重复表头 |
| 上下文增强 | 参考 Anthropic Contextual Retrieval：让模型为父块写一两句"这段在讲哪家公司、哪一期、哪张表" | 只拼进子块的检索文本（向量化和精排用），不给生成模型；默认只做含表格的父块（`CHUNK_CONTEXT_SCOPE=tables`，评测集 553 页约 350 次调用）；按内容缓存 |
| 向量化 | 稠密：jina-embeddings-v3；稀疏：jieba 分词 + BM25 词频 | 稀疏向量的 IDF 由 Qdrant 服务端统计，不用自己维护倒排索引 |
| 写索引 | 子块写入 Qdrant，父块存 PostgreSQL | 新版本写完后原子切换（见下文增量更新）；失败或取消只清理正在构建的版本 |

- **API 与入库解耦**：上传只负责落盘、按内容 sha256 去重、创建任务；解析等重活在 Celery Worker 里跑，API 始终秒回。
- **进度与统计**：每个阶段带权重，前端看到统一的 0–100% 进度和当前阶段；任务详情里有"过滤了几张图、复用了几次描述、调用了几次 VLM、几张坏表转写、复用了多少向量"等统计，方便量化优化效果。
- **协作式取消**：排队中的任务直接撤销；运行中的任务在下一次上报进度时检测到取消标记并退出，只清理正在构建的版本。
- **每个知识库一个 Qdrant collection**，同时存稠密向量和稀疏向量，由 Qdrant 服务端做 RRF 融合。
- **切片查看器**：前端可按文档浏览每个父块 / 子块、所在页码、绑定的表名和上下文说明，回答里的引用也能点开看原文。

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
- **retrieve**：稠密 + 稀疏各召回 30 条 → Qdrant RRF 融合 → Rerank 精排 → 同一父块只留一个子块（把名额让给其他段落）→ 取前 8 条回填父块。返回条数可按三级设置：单次请求的 `top_n` > 知识库配置（前端"检索设置"，或 `PATCH /api/knowledge-bases/{id}` 传 `{"config": {"top_n": 5}}`）> 环境变量 `RERANK_TOP_N`；召回候选数同理（`candidates` / `RETRIEVE_CANDIDATES`）。
- **grade**：不调用模型，只看精排最高分（`AGENTIC_MIN_SCORE`）。简单问题一轮结束，额外开销只花在检索没把握的问题上。
- **refine**：让模型把问题拆分 / 改写成 1–3 个检索查询（拆开对比项、补全公司和年份、换成财报术语），与原问题多路召回、按名次交替合并，**仍以原问题精排**，避免子查询把结果带偏。最多补检 `AGENTIC_MAX_ROUNDS` 轮。
- **generate**：精排结果里有图表切块时，先把原图和问题交给 VLM 定向读取（`ANSWER_VISION_REREAD`，入库时的通用描述可能没写到问题关心的数值），再拼上下文流式生成；英文问题附加"用英文回答"；各节点通过 LangGraph custom stream 推送 `progress` / `citations` / `delta`，由 API 转成 SSE。
- `/search` 接口和离线评测用的是同一张图（去掉 generate），评测的就是线上链路。
- 补检默认关闭（`AGENTIC_RETRIEVAL=false`）：20 题评测里 35% 的题触发补检，命中率没有提升，每题多花 5–10 秒。图结构保留，换数据集后可用 `--agentic` 重新评估。

- 回答中用 `[1]` `[2]` 标注来源，前端点击即可查看原文（高亮命中的子块、显示文件名、页码、章节）。
- Rerank 服务不可用时自动退化为 RRF 排序，问答不中断。
- 每条回答记录检索轮次、每轮查询与最高分、检索 / 重排 / 首字 / 总耗时和 token 用量。

### 链路追踪（Langfuse，可选）

在 `.env` 填入 `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` 即开启，不填则完全不加载。每次问答是一条 trace（按对话聚合成 session），图里每个节点是一个 span，生成和 Embedding 调用通过 Langfuse 的 OpenAI 封装自动记录模型、token 和耗时，并挂在所在节点下。处理个人文档时可设 `LANGFUSE_CAPTURE_CONTENT=false`，只上报结构、耗时和 token，不上报问题、资料和回答原文。

## 技术选型

| 模块 | 选择 | 理由 |
| --- | --- | --- |
| Web 框架 | FastAPI + Pydantic v2 | 异步、类型驱动、自带 OpenAPI 文档 |
| 数据库 | PostgreSQL 16 + SQLAlchemy 2（async）+ Alembic | JSONB 存入库配置和统计；迁移可回滚，CI 中校验模型与迁移一致 |
| 任务队列 | Celery + Redis | 重试、撤销、`acks_late` 防丢任务；跑在 Linux 容器里 |
| 向量库 | Qdrant | 原生混合检索（dense + sparse + RRF）、payload 过滤、多向量（为视觉检索预留） |
| 文档解析 | MinerU 4.4（本机服务，basic 档 ONNX 模型） | 金融文档的难点在表格：先用 PyMuPDF4LLM + Docling 按页路由做了第一版（553 页入库 2.5 小时，宽表仍会串列），换成 MinerU 后同一评测集 Hit@8 从 75% 到 85%；basic 档用 DirectML 在 Intel 核显上推理，比 CPU 快约 3 倍、结果一致。跑在宿主机而不是容器里，是为了用上本机显卡 |
| 模型 | 生成 deepseek-v4-flash（关闭思考）、VLM qwen3.5-35b-a3b、Embedding jina-embeddings-v3、Rerank gte-rerank-v2、裁判 gpt-4.1-mini | 通过 OpenAI 兼容网关调用，按性价比选择，全部可在 `.env` 中替换。生成模型默认思考会让首字延迟到 20 秒以上，关闭后约 6 秒；精排另测过 qwen3-reranker-8b（Hit@1 +5%，但精排耗时 2.6s → 6.0s） |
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

PDF 默认用本机 MinerU 解析（`PDF_PARSER=mineru`）。Windows 上把 MinerU 装进 `data/mineru-venv`、basic 档模型放到 `data/models/mineru`，`start.bat` 会自动在 8010 端口启动 `mineru-api`（`MINERU_DEVICE=gpu` 用 DirectML，没有可用显卡时设为 `cpu`）；容器通过 `host.docker.internal:8010` 访问。MinerU 不可用时自动退回 PyMuPDF4LLM，入库统计里会注明。

可选的 Docling 对照组需要 `INSTALL_DOCLING=true` 重新构建 Worker 镜像，并把模型下载到 `data/models/docling`（约 760 MB，只读挂载、离线加载）：

```bash
pip install docling
docling-tools models download -o data/models/docling layout tableformer picture_classifier rapidocr
```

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
| GET | `/api/documents/{id}/file` | 下载 / 预览原文件 |
| GET | `/api/documents/{id}/chunks` | 切片列表（只返回线上版本，切片查看器用） |
| GET | `/api/chunks/{id}`、`/api/chunks/{id}/image` | 单个切片详情、切片对应的原图（图表 / 坏表截图） |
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
    ingest/         文档解析（MinerU 客户端与结构转换、PyMuPDF / Docling 路由）、父子块切分
    services/       模型客户端、稀疏向量、Qdrant 封装、检索、问答图（LangGraph）、链路追踪、文件存储
    worker/         Celery 应用、流水线框架与各入库阶段
  evaluation/       评测集生成（prepare）与评测、对比报告（run）
  alembic/          数据库迁移（含切片版本化）
  tests/            API 与流水线测试
frontend/
  src/api           axios 封装与接口类型
  src/views         登录、知识库列表、知识库详情（上传 / 进度 / 统计）、问答页（流式 / 引用）
docker-compose.yml
```

## 评测

### 数据集

| 评测集 | 用途 | 题目 | 文档 |
| --- | --- | --- | --- |
| `finrag20` 开发集 | 每次改动都跑，用来定位问题、做消融 | ViDoRe V3 金融子集 10 道英文题 + FinRAGBench-V 10 道中文题 | 美国银行 2024 年 10-K 全本（305 页）+ 10 份年报 / 研报（各取答案页前后 12 页），共 553 页 |
| `finrag50` 保留集 | 只在最后验收时跑一次，不据此调参 | ViDoRe V3 25 道（美国银行未用过的题 + 摩根士丹利 10-K）+ FinRAGBench-V 25 道（18 份开发集没用过的报告） | 题目不与开发集重叠（`prepare.py` 生成时校验）；中文报告和摩根士丹利 10-K 是开发集没出现过的文档，美国银行 10-K 与开发集相同 |

开发集被反复用来找问题和调参，分数会偏乐观；对外报告以保留集为准。题型覆盖表格计算、表格比较、图表抽取、图表计算和文本问答，中文报告里有扫描件、文字层乱码的 PDF 和跨页宽表。

### 怎么评

评测全程走真实 API（上传 → 入库 → 检索 → 流式问答），测到的就是前端用户看到的效果，检索参数用请求参数切换，不用重新入库。

- **检索**：Hit@1 / 3 / 8（前 k 条里有标准页：文件 + 页码）、MRR、精排前召回（30 条候选里有没有标准页，用来区分"没召回"和"排错了"）。
- **答案**：裁判模型按 SimpleQA / CRAG 的四分类判 正确 / 部分正确 / 错误 / 未回答，汇总成准确率、答错率、未答率和 CRAG 得分（1 / 0.5 / −1 / 0，答错比不答扣分更重）。裁判先为每道题生成固定的验收要点再逐条核对（RubricBench 的做法），投 3 票取中位数压低单次打分的波动。
- **忠实度**：参考 RAGAS Faithfulness，把回答拆成陈述逐条核对是否有检索资料支撑。
- **成本与延迟**：检索 / 精排 / 首字 / 总耗时，入库各阶段耗时、VLM 和上下文调用次数、复用的向量数。
- 参考答案有误的题（如算式自相矛盾、漏了答案项）逐题核对后在 `REFERENCE_FIXES` 里修正并写明原因，原答案保留在 `answer_original`。

```bash
# 评测集放在 data/eval/<评测集>/（questions.json + docs/*.pdf），由 evaluation/prepare.py 从原始数据集生成
# 1. 入库：每种入库配置建一个知识库；代码改了解析 / 切块后用 --reingest 增量更新
docker compose exec backend python -m evaluation.run ingest --kb eval-v3 --parser mineru
docker compose exec backend python -m evaluation.run ingest --kb eval-v3 --parser mineru --reingest

# 2. 评测：检索配置用参数切换
docker compose exec backend python -m evaluation.run run --kb eval-v3 --tag v5-gte
docker compose exec backend python -m evaluation.run run --kb eval-v3 --tag v5-qwen8b --rerank-model qwen3-reranker-8b
docker compose exec backend python -m evaluation.run run --kb eval-v3 --tag v5-dense --mode dense --no-rerank --no-answer
#   其他消融：--no-dedupe（不按父块去重）、--candidates 50、--agentic（自适应补检）、--context-notes

# 3. 汇总：生成 results/compare.md（总表、按题型、入库开销）
docker compose exec backend python -m evaluation.run keypoints   # 生成验收要点（只需一次）
docker compose exec backend python -m evaluation.run rejudge     # 裁判规则升级后给旧结果重新打分
docker compose exec backend python -m evaluation.run compare

# 保留集：所有子命令加 --data，结果单独写到 results/finrag50/
docker compose exec backend python -m evaluation.run --data /data/eval/finrag50 ingest --kb eval-50 --parser mineru
```

`--no-answer` 只测检索（不调用生成和裁判模型，几乎零成本）；`--limit 3` 先跑 3 题试通流程。

### 结果（开发集 20 题）

所有版本都用当前裁判（v7）重新打分，数字可直接比较。

| 版本 | 主要改动 | Hit@1 | Hit@8 | MRR | 准确率 | CRAG 得分 | 首字 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| v1 | PyMuPDF4LLM + Docling 按页路由，生成模型默认思考 | 60% | 75% | 0.65 | 40% | 33% | 24.6s |
| v1-nothink | 关闭生成模型思考 | 60% | 75% | 0.66 | 40% | 30% | 7.4s |
| v2 | 换 MinerU 解析（合并单元格展开、跨页续表拼接） | 65% | 85% | 0.72 | 50% | 25% | 5.6s |
| v3 | 多行表头合并，回答时回看原图，上下文增强（表格父块），乱码页走 OCR，精排后父块去重 | 70% | 85% | 0.75 | 55% | 35% | 6.0s |
| v4 | 表名 / 注释绑定到表格，坏表改由 VLM 转写，英文题用英文答 | 75% | 85% | 0.80 | 65% | 55% | 8.6s |
| **v5** | 生成时不再附上下文说明（它会以偏概全） | **75%** | **85%** | **0.80** | **70%** | **57%** | 11.5s |
| v5 + qwen3-reranker-8b | 只换精排模型 | 80% | 95% | 0.86 | 70% | 53% | 12.4s |

- 中文表格题准确率 33% → 100%，英文 10-K 题 40% → 50%（换 8B 精排后 60%）。最终版忠实度 100%，答错率 15%。
- 入库：553 页从 2.5 小时（Docling 路由 341 页）降到 40 分钟（MinerU）；改了切块逻辑后增量重新入库 5 分钟，4396 个子块里 3423 个直接复用旧向量。
- 首字时间包含检索、精排和回答前的原图回看：v5 平均检索 2.8s、精排 2.6s、回看原图 2.0s（20 题中 8 题触发），其余是生成模型的首字延迟（经网关，波动较大）。
- 剩余错误：10-K 长文档的表格页检索漏（3 题）、图表数值读错、无标题图表把模型带偏。

### 结果（保留集 50 题）

保留集在开发集定型之后只跑了一次，代码没有据此调整。

| 精排模型 | Hit@1 | Hit@3 | Hit@8 | MRR | 精排前召回 | 准确率 | 答错率 | 未答率 | CRAG 得分 | 忠实度 | 精排耗时 | 首字 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gte-rerank-v2（默认） | 78% | 88% | 92% | 0.83 | 94% | 64% | 14% | 12% | 55% | 100% | 2.3s | 6.5s |
| qwen3-reranker-8b | 72% | 82% | 90% | 0.78 | 94% | 70% | 14% | 8% | 60% | 97% | 5.5s | 12.8s |

按文档来源拆开看（准确率）：

| 文档 | 题数 | gte-rerank-v2 | qwen3-reranker-8b |
| --- | --- | --- | --- |
| 中文报告（开发集未出现） | 25 | 68% | 68% |
| 摩根士丹利 10-K（开发集未出现） | 12 | 50% | 75% |
| 美国银行 10-K（与开发集同一份文档，题目不同） | 13 | 69% | 69% |
| **开发集未出现的文档合计** | 37 | **62%** | **70%** |

- 保留集准确率（64% / 70%）与开发集（70%）接近，开发集上的改进没有明显过拟合；用 gte 时中文表格、图表题的检索 Hit@8 为 100%。
- gte 的检索排名更靠前（Hit@1 78% vs 72%），但 qwen3-reranker-8b 在英文 10-K 上准确率更高（72% vs 60%），代价是精排耗时约 2.4 倍。默认保留 gte，对英文长报告可按知识库或请求换用 8B。
- 命中时的排名：gte 有 2 题排在第 6、8 位，qwen3-reranker-8b 全部在前 5 位；所以返回条数做成了可配置项（见问答链路），用 8B 精排时可以降到 5 条省 token。
- 入库 902 页约 60 分钟（MinerU 解析 + 137 次 VLM + 466 次上下文增强 + 向量化）；入库统计里的 6125 秒包含一次 MinerU 进程卡死的约 42 分钟，这里已扣除。
- 主要错误（gte）：摩根士丹利 10-K 有 4 题未答，其中 2 题标准页没召回、2 题排在第 6、8 位（换 8B 精排后只剩 1 题未答）；中文题有 7 题标准页排在第 1 位仍答错或答不出，多是表格计算和图表读数出错，瓶颈在生成和读图而不在检索。

## 路线图

- [x] **M1 骨架**：认证、知识库与文档管理、可取消的异步入库任务、前端管理页、CI、Docker Compose
- [x] **M2 完整可用版**：多格式解析、图片过滤与描述缓存、父子块、混合检索 + Rerank、流式问答带引用、问答页
- [x] **M3 优化与评测**：MinerU 解析与 PyMuPDF / Docling 对比、表格 / 图表专项处理、上下文增强、切片级增量更新、LangGraph 问答图与自适应补检（评测后默认关闭）、Langfuse 追踪、20 题开发集 + 50 题保留集评测
- [ ] **后续**：视觉检索（页面截图多向量，补长文档表格页的漏检）、无标题图表的归属识别、权限与多用户

## 数据与隐私

上传文件、评测数据和本地 `.env` 都在 `.gitignore` 中，不会进入仓库。个人金融文档只在本地处理。
