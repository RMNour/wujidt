from celery import Celery
import os
from dotenv import load_dotenv
from celery.signals import worker_ready

load_dotenv()

REDIS_URL = os.getenv("REDIS_URL","redis://localhost:6379")

celery_app = Celery(
    "worker",
    broker = REDIS_URL,
    backend= REDIS_URL,
    include= ["app.tasks"]
)

celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
    result_expires=3600,
    # Re-queue task if worker dies mid-execution (fixes Flutter-exit drop)
    task_acks_late=True,
    task_reject_on_worker_lost=True,
)

@worker_ready.connect
def preload_clip_model(**kwargs):
    print("Pre-loading CLIP model in Celery worker...")
    from app.services.embedding import _load_model
    _load_model()
    print("CLIP model ready in Celery worker! ✅")