from pydantic import BaseModel
from typing import Optional
from datetime import datetime
from app.enum import JobStatus


class JobResponse(BaseModel):
    id: int
    image_id: int
    status: JobStatus
    processed_count: Optional[int] = None
    total_count: Optional[int] = None
    error_msg: Optional[str] = None
    last_step: Optional[str] = None

    class Config:
        from_attributes = True
