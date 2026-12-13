@echo off
chcp 65001 >nul
cd /d "%~dp0"
rem 用法：logs.bat             查看后端和 Worker 的实时日志
rem       logs.bat worker      只看某个服务（backend / worker / postgres / redis / qdrant / frontend）
rem 按 Ctrl+C 退出查看，服务不会停止
if "%~1"=="" (
  docker compose logs -f --tail 100 backend worker
) else (
  docker compose logs -f --tail 100 %*
)
