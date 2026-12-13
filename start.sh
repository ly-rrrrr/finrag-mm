#!/usr/bin/env bash
# macOS / Linux 一键启动：./start.sh（git pull 之后用 ./start.sh build）
set -euo pipefail
cd "$(dirname "$0")"
if [ ! -f .env ]; then
  cp .env.example .env
  echo "已生成 .env，请填写 JWT_SECRET 和 LLM_API_KEY 后重新运行"
  exit 1
fi
docker compose up -d ${1:+--build}
echo "等待后端就绪..."
for _ in $(seq 60); do
  if [ "$(curl -s -o /dev/null -w '%{http_code}' http://localhost:8000/api/health)" = "200" ]; then
    echo "FinRAG-MM 已启动：http://localhost:8080 （停止：docker compose down）"
    exit 0
  fi
  sleep 2
done
echo "后端 2 分钟内没有就绪："
docker compose logs --tail 40 backend
exit 1
