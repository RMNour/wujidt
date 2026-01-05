# Infrastructure Setup

## Prerequisites

- Docker Desktop installed ([Download here](https://www.docker.com/products/docker-desktop/))

## Services

| Service | Port | Purpose |
|---------|------|---------|
| PostgreSQL | 5432 | Database |
| Redis | 6379 | Job queue & caching |

## How to Start
```bash
# Start all services
docker-compose up -d

# Check if running
docker ps
```

## How to Stop
```bash
# Stop services (keeps data)
docker-compose down

# Stop and DELETE all data (careful!)
docker-compose down -v
```

## Connection Details

### PostgreSQL
- Host: `localhost`
- Port: `5432`
- Database: `segmentation_db`
- Username: `myapp`
- Password: `myapp123`
- URL: `postgresql://myapp:myapp123@localhost:5432/segmentation_db`

### Redis
- Host: `localhost`
- Port: `6379`
- URL: `redis://localhost:6379`

## Backend Setup

1. Get into Backend Folder:
```bash
   cd backend
```

2. Install dependencies:
```bash
   pip install -r requirements.txt
```

3. Run the app:
```bash
   uvicorn app.main:app --reload
```

## Useful Commands
```bash
# View PostgreSQL logs
docker logs segmentation_db

# View Redis logs
docker logs segmentation_redis

# Connect to PostgreSQL
docker exec -it segmentation_db psql -U myapp -d segmentation_db

# Test Redis
docker exec -it segmentation_redis redis-cli ping
```

## Troubleshooting

### Port already in use
```bash
# Check what's using the port
lsof -i :5432
lsof -i :6379

# Kill the process
kill -9 <PID>
```

### Reset everything
```bash
docker-compose down -v
docker-compose up -d
```