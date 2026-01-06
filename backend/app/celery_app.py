from celery import Celery
import os
from dotenv import load_dotenv

load_dotenv()

REDIS_URL = os.getenv("REDIS_URL","redis://localhost:6379")

celery_app = Celery(
    "worker",
    broker = REDIS_URL,
    backend= REDIS_URL,
    include= ["app.tasks"]
)

celery_app.conf.update(
    task_serializer = "json",
    accept_contnet = ["json"],
    result_serializer = "json",
    timezone = "UTC",
    enable_uts = True,
    result_expires =3600
)