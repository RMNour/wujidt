from pydantic import BaseModel
from typing import Optional , List
from datetime import datetime
from app.enum import JobStatus


class JobResponse(BaseModel):
    id:int
    image_id:int
    status : JobStatus
    processed_count:Optional[int]
    total_count:Optional[int]
    error_msg:Optional[str]
    class Config:
        from_attributes = True
    