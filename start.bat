@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

rem 用法：start.bat          直接启动（日常使用）
rem       start.bat build    重新构建镜像后启动（git pull 之后用）

if not exist .env goto no_env

docker info >nul 2>&1
if not errorlevel 1 goto docker_ready
echo 正在启动 Docker Desktop，请稍候...
start "" "%ProgramFiles%\Docker\Docker\Docker Desktop.exe"
set /a tries=0
:wait_docker
timeout /t 3 /nobreak >nul
docker info >nul 2>&1
if not errorlevel 1 goto docker_ready
set /a tries+=1
if %tries% geq 60 goto docker_timeout
goto wait_docker

:docker_ready
rem 后端在宿主机上的端口：默认 8001（8000 常被 Xshell 等软件的端口转发占用），可在 .env 里写 BACKEND_PORT=xxxx
set BACKEND_PORT=8001
for /f "tokens=2 delims==" %%p in ('findstr /b /c:"BACKEND_PORT=" .env 2^>nul') do set BACKEND_PORT=%%p

rem MinerU 本地解析服务（PDF_PARSER=mineru 时使用）。装在 data\mineru-venv，没装就跳过
if not exist "data\mineru-venv\Scripts\mineru-api.exe" goto mineru_done
set CODE=
for /f %%c in ('curl.exe -s -o nul -w "%%{http_code}" http://127.0.0.1:8010/v1/health') do set CODE=%%c
if "%CODE%"=="200" goto mineru_done
echo 正在启动 MinerU 解析服务（端口 8010）...
set PYTHONUTF8=1
set "MINERU_MODEL_BASE_DIR=%~dp0data\models\mineru"
set MINERU_MODEL_SOURCE=local
rem 推理设备：gpu = DirectML（Intel Arc 核显实测比 CPU 快 2.7-3.4 倍，结果完全一致）；没有可用显卡时改成 cpu
if not defined MINERU_DEVICE set MINERU_DEVICE=gpu
set MINERU_MODEL_ONNX_DEVICE=%MINERU_DEVICE%
rem concurrency 2：单个解析任务只用 4-5 个核，两份文档并行更快（对应 Worker 并发 2）
start "mineru-api" /min "%~dp0data\mineru-venv\Scripts\mineru-api.exe" --host 0.0.0.0 --port 8010 --tier basic --concurrency 2 --preload-models
:mineru_done

set BUILD=
if /i "%~1"=="build" set BUILD=--build
if defined BUILD echo 正在重新构建镜像，第一次可能需要十几分钟...
docker compose up -d %BUILD%
if errorlevel 1 goto compose_failed
rem 重新构建后，旧镜像会变成无标签的"悬空镜像"，清掉以免占磁盘（只删无标签镜像，不影响在用的）
if defined BUILD docker image prune -f >nul

echo 等待后端就绪...
set /a tries=0
:wait_api
timeout /t 2 /nobreak >nul
set CODE=
for /f %%c in ('curl.exe -s -o nul -w "%%{http_code}" http://localhost:%BACKEND_PORT%/api/health') do set CODE=%%c
if "%CODE%"=="200" goto api_ready
set /a tries+=1
if %tries% geq 60 goto api_timeout
goto wait_api

:api_ready
echo.
echo  FinRAG-MM 已启动
echo    页面：    http://localhost:8080
echo    接口文档：http://localhost:%BACKEND_PORT%/docs
if exist "data\mineru-venv\Scripts\mineru-api.exe" echo    MinerU：  http://localhost:8010/docs （最小化窗口 mineru-api）
echo    查看日志：logs.bat
echo    停止服务：stop.bat
echo.
start "" http://localhost:8080
exit /b 0

:no_env
copy .env.example .env >nul
echo 已根据 .env.example 生成 .env，请填写 JWT_SECRET 和 LLM_API_KEY，保存后重新运行 start.bat
notepad .env
pause
exit /b 1

:docker_timeout
echo Docker Desktop 启动超时，请手动打开 Docker Desktop 后重试
pause
exit /b 1

:compose_failed
echo 启动失败，请查看上面的报错
pause
exit /b 1

:api_timeout
echo 后端 2 分钟内没有就绪，下面是最近的日志：
docker compose ps
docker compose logs --tail 40 backend
pause
exit /b 1
