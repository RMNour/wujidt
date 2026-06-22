#!/bin/bash

set -e

ROOT="$(cd "$(dirname "$0")" && pwd)"
BACKEND="$ROOT/backend"
ENV_FILE="$BACKEND/.env"

# Fix REDIS_URL to use localhost instead of docker service name
sed -i '' 's|redis://redis:|redis://localhost:|g' "$ENV_FILE"

echo "Starting Postgres and Redis..."
docker compose -f "$ROOT/docker-compose.yml" up postgres redis -d

echo "Waiting for Postgres to be ready..."
until docker exec segmentation_db pg_isready -U myapp -d segmentation_db -q 2>/dev/null; do
  sleep 1
done
echo "Postgres ready."

cd "$BACKEND"

VENV="$ROOT/.venv/bin/activate"

# Run FastAPI, Celery, and Cloudflare tunnel in separate Terminal windows
osascript <<EOF
tell application "Terminal"
  do script "source '$VENV' && cd '$BACKEND' && uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload"
  do script "source '$VENV' && cd '$BACKEND' && celery -A app.celery_app worker --loglevel=info --concurrency=1 --pool=solo"
  do script "cloudflared tunnel --url http://localhost:8000"
end tell
EOF

echo ""
echo "Backend: http://localhost:8000"
echo "Docs:    http://localhost:8000/docs"
echo ""
echo "To stop: docker compose stop postgres redis"
