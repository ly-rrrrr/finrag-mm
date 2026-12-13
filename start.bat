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
set BUILD=
if /i "%~1"=="build" set BUILD=--build
if defined BUILD echo 正在重新构建镜像，第一次可能需要十几分钟...
docker compose up -d %BUILD%
if errorlevel 1 goto compose_failed

echo 等待后端就绪...
set /a tries=0
:wait_api
timeout /t 2 /nobreak >nul
set CODE=
for /f %%c in ('curl.exe -s -o nul -w "%%{http_code}" http://localhost:8000/api/health') do set CODE=%%c
if "%CODE%"=="200" goto api_ready
set /a tries+=1
if %tries% geq 60 goto api_timeout
goto wait_api

:api_ready
echo.
echo  FinRAG-MM 已启动
echo    页面：    http://localhost:8080
echo    接口文档：http://localhost:8000/docs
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
