@echo off
chcp 65001 >nul
cd /d "%~dp0"
rem 停止并移除容器。数据库、向量库和上传的文件保存在 Docker 数据卷里，不会丢失
docker compose down
rem 关掉 start.bat 打开的 MinerU 窗口
taskkill /FI "WINDOWTITLE eq mineru-api*" /T /F >nul 2>&1
echo.
echo  FinRAG-MM 已停止，数据已保留。下次运行 start.bat 即可继续使用
pause
