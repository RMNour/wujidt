#!/bin/bash

ROOT="$(cd "$(dirname "$0")" && pwd)"

echo "Stopping uvicorn..."
pkill -f "uvicorn app.main:app" 2>/dev/null && echo "  uvicorn stopped." || echo "  uvicorn was not running."

echo "Stopping celery..."
pkill -f "celery -A app.celery_app" 2>/dev/null && echo "  celery stopped." || echo "  celery was not running."

echo "Stopping Docker containers..."
docker compose -f "$ROOT/docker-compose.yml" stop postgres redis
echo "  Docker containers stopped."
